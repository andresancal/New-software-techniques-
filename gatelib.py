"""Shared pieces of the wake-up gate pipeline: config, frames, protocols, backends."""
import ast, glob, hashlib, os, time, types
import numpy as np
import yaml
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def load_config(path=None):
    return yaml.safe_load(open(path or os.environ.get("GATE_CONFIG") or os.path.join(HERE, "config.yaml")))


# ---------- frames ----------
def frame_paths(folder):
    out = sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(IMG_EXT))
    if not out:
        raise FileNotFoundError(f"no images in {folder}")
    return out


def to_input(img, width, height):
    """Resize exactly as gate.py does: RGB, bilinear, no crop. Grey images get three equal channels."""
    return np.asarray(img.convert("RGB").resize((width, height), Image.BILINEAR))


def load_inputs(items, width, height):
    """items: image paths or PIL images."""
    return np.stack([to_input(i if isinstance(i, Image.Image) else Image.open(i), width, height) for i in items])


class AkidaGate:
    """The converted Akida model as a gate object (software backend), same interface as other_gates."""

    def __init__(self, fbz, key="akida", label="Akida gate, 96x64, trained from scratch"):
        import akida
        self.model, self.key, self.label = akida.Model(fbz), key, label
        self.h, self.w, _ = self.model.input_shape

    def fit(self, keyframes):
        return self

    def score(self, items):
        pot = self.model.predict(load_inputs(items, self.w, self.h)).reshape(len(items), -1)
        return pot.max(1), pot.argmax(1)


def play(source):
    """Yield (name, PIL image) from a list of image paths, a folder of frames, or a video file."""
    if isinstance(source, (list, tuple)):
        for p in source:
            yield os.path.basename(p), Image.open(p)
    elif os.path.isdir(source):
        yield from play(frame_paths(source))
    elif source.lower().endswith(VIDEO_EXT):
        import cv2
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {source}")
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield f"frame{i:06d}", Image.fromarray(bgr[:, :, ::-1])
            i += 1
        cap.release()
    else:
        raise ValueError(f"{source} is not a folder of frames or a video file")


class CausalMean:
    """Mean of the last k scores, as the host does it frame by frame."""

    def __init__(self, k):
        self.k, self.buf = k, []

    def __call__(self, s):
        self.buf = (self.buf + [float(s)])[-self.k:]
        return sum(self.buf) / len(self.buf)


# ---------- protocols ----------
# A protocol is a dict:
#   keyframes  list of image paths, one per stored keyframe (the gate has one output per keyframe)
#   queries    list of image paths, the replayed sequence
#   revisit    int array per query frame: 1 revisit, 0 new frame, -1 not scored
#   truth      int array per query frame: index of the matching keyframe, -1 if none
#   xy         optional: position per query frame in metres, for the host's distance trigger
#   train_images, train_labels   optional: several training images per keyframe and the keyframe of each
def gardens_protocol(cfg, fold="A", query="day_right"):
    root, g = os.path.join(HERE, cfg["data"]["gardens"]), cfg["gardens"]
    lo, hi = g["folds"][fold]
    n = g["n_frames"]
    for t in (g["keyframe_traverse"], query):
        if not os.path.exists(f"{root}/{t}/Image000.jpg"):
            raise SystemExit(f"error: GardensPoint images not found: expected {root}/{t}/Image000.jpg ... Image{n - 1:03d}.jpg")
    idx = np.arange(n)
    revisit = ((idx >= lo) & (idx < hi)).astype(int)
    return {"name": f"gardens_{fold}_{query}",
            "keyframes": [f"{root}/{g['keyframe_traverse']}/Image{i:03d}.jpg" for i in range(lo, hi)],
            "queries": [f"{root}/{query}/Image{i:03d}.jpg" for i in range(n)],
            "revisit": revisit, "truth": np.where(revisit == 1, idx - lo, -1)}


def kitti_protocol(cfg, seq="06", guard=True):
    """Keyframes from the first part of the drive, the rest is the query.

    Labels per query frame (key "revisit"): 1 known, 0 new, -1 excluded from evaluation.
      known     a stored keyframe is within revisit_radius_m and more than temporal_gap_frames away in time
      excluded  boundary: a keyframe is within the radius but only temporal neighbours are (the robot has
                just left the mapped part, this is not a new location)
                guard: the frame is within temporal_gap_frames of any keyframe, so nothing evaluated is
                temporally adjacent to an image the gate was trained on
                band (off by default): not known, but a keyframe is within ignore_band_m. Frames a few
                metres outside the radius show the same scene as the keyframe
      new       everything else
    guard=False gives the labels of the first version of this protocol (no temporal guard).
    """
    root, k = os.path.join(HERE, cfg["data"]["kitti"]), cfg["kitti"]
    if not glob.glob(f"{root}/sequences/{seq}/image_0/*.png") or not os.path.exists(f"{root}/poses/{seq}.txt"):
        raise SystemExit(f"error: KITTI sequence {seq} is not in {root}. Download it with: python prep_kitti.py --seq {seq}")
    paths = frame_paths(f"{root}/sequences/{seq}/image_0")
    frame = np.array([int(os.path.basename(p)[:6]) for p in paths])
    xy = np.loadtxt(f"{root}/poses/{seq}.txt").reshape(-1, 3, 4)[:, [0, 2], 3][frame]
    n_map = int(len(paths) * k["map_fraction"])
    kf = [0]
    for i in range(1, n_map):
        if np.linalg.norm(xy[i] - xy[kf[-1]]) >= k["keyframe_spacing_m"]:
            kf.append(i)
    kf, q = np.array(kf), np.arange(n_map, len(paths))
    d = np.linalg.norm(xy[q][:, None] - xy[kf][None], axis=2)
    gap = frame[q][:, None] - frame[kf][None]
    far = gap > k["temporal_gap_frames"]
    near = d <= k["revisit_radius_m"]
    known = (near & far).any(1)
    boundary = near.any(1) & ~known
    guarded = (gap.min(1) <= k["temporal_gap_frames"]) & ~boundary if guard else np.zeros(len(q), bool)
    band = ~known & ~boundary & ~guarded & (d.min(1) <= k.get("ignore_band_m", 0))
    revisit = np.where(boundary | guarded | band, -1, np.where(known, 1, 0))
    truth = np.where(known, np.where(far, d, np.inf).argmin(1), -1)
    return {"name": f"kitti_{seq}", "keyframes": [paths[i] for i in kf], "queries": [paths[i] for i in q],
            "revisit": revisit, "truth": truth,
            "query_frames": frame[q], "keyframe_frames": frame[kf], "nearest": d.argmin(1), "nearest_m": d.min(1),
            "xy": xy[q], "excluded": {"boundary": int(boundary.sum()), "guard": int(guarded.sum()), "band": int(band.sum())}}


def read_frames_csv(folder):
    """frames.csv written by prep_stlucia.py: one row per extracted frame, with its GPS position."""
    import csv
    f = os.path.join(folder, "frames.csv")
    if not os.path.exists(f):
        raise SystemExit(f"error: {f} not found. Put the video and its GPS file in {folder} and run: python prep_stlucia.py")
    rows = list(csv.DictReader(open(f)))
    if not rows:
        raise SystemExit(f"error: {f} is empty. Run again: python prep_stlucia.py")
    num = lambda k: np.array([float(r[k]) for r in rows])
    return {"paths": [os.path.join(folder, "frames", r["file"]) for r in rows], "lat": num("lat"), "lon": num("lon"),
            "dist": num("dist_m"), "heading": num("heading_deg")}


def metres(lat, lon, lat0, lon0):
    """Local east/north in metres around (lat0, lon0). Good to centimetres over a few kilometres."""
    r = 6371000.0
    return np.stack([np.radians(lon - lon0) * r * np.cos(np.radians(lat0)), np.radians(lat - lat0) * r], 1)


def stlucia_protocol(cfg, fold="A", query=None):
    """Same route driven again at another time of day (St Lucia), labels from GPS.

    Keyframes: one every keyframe_spacing_m along the fold's part of the keyframe traverse.
    Query: every extracted frame of another traverse. Labels per query frame (key "revisit"):
      known (1)      a keyframe within known_radius_m whose heading differs by at most heading_deg
      new (0)        no keyframe within new_radius_m
      excluded (-1)  band: nearest keyframe between the two radii (GPS is good to a few metres only)
                     heading: a keyframe within known_radius_m, but only with another heading (the
                     same road in the other direction, or a crossing)
    """
    c, root = cfg["stlucia"], os.path.join(HERE, cfg["data"]["stlucia"])
    query = query or c["query_traverses"][0]
    if query == c["keyframe_traverse"]:
        raise SystemExit("error: the query traverse is the keyframe traverse. Choose another one with --query.")
    m, q = read_frames_csv(f"{root}/{c['keyframe_traverse']}"), read_frames_csv(f"{root}/{query}")
    lo, hi = c["folds"][fold]
    kf, last = [], -np.inf
    for i in np.flatnonzero((m["dist"] >= lo) & (m["dist"] < hi)):
        if m["dist"][i] - last >= c["keyframe_spacing_m"]:
            kf.append(i)
            last = m["dist"][i]
    if len(kf) < 10:
        raise SystemExit(f"error: only {len(kf)} keyframes in fold {fold} ({lo}-{hi} m) of {c['keyframe_traverse']}. "
                         "Check route_m and folds in config.yaml, and python prep_stlucia.py --check")
    kf = np.array(kf)
    mxy, qxy = metres(m["lat"], m["lon"], m["lat"][0], m["lon"][0]), metres(q["lat"], q["lon"], m["lat"][0], m["lon"][0])
    d = np.linalg.norm(qxy[:, None] - mxy[kf][None], axis=2)
    turn = np.abs((q["heading"][:, None] - m["heading"][kf][None] + 180) % 360 - 180)
    match = (d <= c["known_radius_m"]) & (turn <= c["heading_deg"])
    known = match.any(1)
    other_heading = (d <= c["known_radius_m"]).any(1) & ~known
    band = ~known & ~other_heading & (d.min(1) <= c["new_radius_m"])
    revisit = np.where(known, 1, np.where(other_heading | band, -1, 0))
    truth = np.where(known, np.where(match, d, np.inf).argmin(1), -1)
    return {"name": f"stlucia_{fold}_{query}", "keyframes": [m["paths"][i] for i in kf], "queries": q["paths"],
            "revisit": revisit, "truth": truth, "nearest": d.argmin(1), "nearest_m": d.min(1), "xy": qxy,
            "keyframe_xy": mxy[kf], "excluded": {"band": int(band.sum()), "heading": int(other_heading.sum())}}


def read_cold(folder):
    """One run of COLD written by prep_cold.py: image paths, time, position (m), heading (rad), room label."""
    import csv, re
    f = os.path.join(folder, "frames.csv")
    if not os.path.exists(f):
        raise SystemExit(f"error: {f} not found. Get the run with: bash get_cold.sh {os.path.basename(folder)}")
    rows = list(csv.DictReader(open(f)))
    room = {}
    if os.path.exists(f"{folder}/places.lst"):
        for line in open(f"{folder}/places.lst"):
            name, label = line.split()[:2]
            room[re.search(r"t(\d+\.\d+)_", name).group(1)] = label
    xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    return {"paths": [os.path.join(folder, "frames", r["file"]) for r in rows], "t": np.array([float(r["t"]) for r in rows]),
            "xy": xy, "a": np.array([float(r["a"]) for r in rows]), "room": np.array([room.get(r["t"], "?") for r in rows]),
            "dist": np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])}


def turn_deg(a, b):
    """Absolute heading difference in degrees between angles in radians (arrays broadcast)."""
    return np.abs(np.degrees((a - b + np.pi) % (2 * np.pi) - np.pi))


def cold_protocol(cfg, views="1", query=None, c=None):
    """Indoor robot, the same rooms in several runs under different light (COLD). Several views per keyframe.

    Keyframes: poses of the reference run inside the mapped rooms, a new one after keyframe_spacing_m of
    travel or keyframe_turn_deg of turning (an indoor robot turns on the spot).
    Views: for every training run of the setting `views`, the frame closest to the keyframe's pose, if one
    is within known_radius_m and heading_deg. Key "train_images" lists them (reference run first), key
    "train_labels" gives the keyframe of each. A keyframe has at most one view per run.
    Query: a held-out run (never a training run), every query_stride-th frame. Labels (key "revisit"):
      known (1)      a keyframe within known_radius_m with heading within heading_deg
      new (0)        no keyframe within new_radius_m: the rooms that are not in the map
      excluded (-1)  band: between the two radii; heading: a keyframe is close but the robot looks elsewhere
    """
    c, root = c or cfg["cold"], os.path.join(HERE, cfg["data"]["cold"])
    views = str(views)
    sessions = c["train_sessions"][views]
    query = query or c["heldout_sessions"][0]
    if query in {s for v in c["train_sessions"].values() for s in v}:
        raise SystemExit(f"error: {query} is a training run. The query must be one of the held-out runs {c['heldout_sessions']}.")
    ref = read_cold(f"{root}/{c['reference']}")
    if sessions[0] != c["reference"]:
        raise SystemExit("error: the first training run of every setting must be the reference run")
    kf = []
    for i in np.flatnonzero(~np.isin(ref["room"], c["rooms_not_mapped"])):
        if not kf or i - kf[-1] > 1 and ref["room"][i - 1] in c["rooms_not_mapped"] \
                or ref["dist"][i] - ref["dist"][kf[-1]] >= c["keyframe_spacing_m"] \
                or turn_deg(ref["a"][i], ref["a"][kf[-1]]) >= c["keyframe_turn_deg"]:
            kf.append(i)
    kf = np.array(kf)
    kxy, ka = ref["xy"][kf], ref["a"][kf]

    def near(run):
        """Distance to every keyframe, with inf where the heading differs too much."""
        d = np.linalg.norm(run["xy"][:, None] - kxy[None], axis=2)
        return d, np.where(turn_deg(run["a"][:, None], ka[None]) <= c["heading_deg"], d, np.inf)

    train_images, train_labels, train_session, train_xy, train_room, found = [], [], [], [], [], {}
    for s in sessions:
        run = ref if s == c["reference"] else read_cold(f"{root}/{s}")
        _, d = near(run)
        d[np.isin(run["room"], c["rooms_not_mapped"])] = np.inf      # no training image from a room outside the map
        best = d.argmin(0)
        ok = d[best, np.arange(len(kf))] <= c["known_radius_m"]
        if s == c["reference"]:
            best, ok = kf, np.ones(len(kf), bool)
        found[s] = int(ok.sum())
        for k in np.flatnonzero(ok):
            train_images.append(run["paths"][best[k]])
            train_labels.append(int(k))
            train_session.append(s)
            train_xy.append(run["xy"][best[k]])
            train_room.append(str(run["room"][best[k]]))
    q = read_cold(f"{root}/{query}")
    idx = np.arange(0, len(q["paths"]), c["query_stride"])
    q = {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in q.items()}
    d_all, d = near(q)
    known = d.min(1) <= c["known_radius_m"]
    other_heading = (d_all.min(1) <= c["known_radius_m"]) & ~known
    band = ~known & ~other_heading & (d_all.min(1) <= c["new_radius_m"])
    revisit = np.where(known, 1, np.where(other_heading | band, -1, 0))
    return {"name": f"cold_v{views}_{query}", "keyframes": [ref["paths"][i] for i in kf], "queries": q["paths"],
            "revisit": revisit, "truth": np.where(known, d.argmin(1), -1), "nearest": d_all.argmin(1), "nearest_m": d_all.min(1),
            "xy": q["xy"], "query_room": q["room"], "query_heading": q["a"], "keyframe_xy": kxy, "keyframe_room": ref["room"][kf],
            "train_images": train_images, "train_labels": np.array(train_labels), "train_session": train_session,
            "train_xy": np.array(train_xy), "train_room": train_room, "views_found": found, "train_sessions": sessions,
            "excluded": {"band": int(band.sum()), "heading": int(other_heading.sum())}}


def cold2_protocol(cfg, split="A", setting="1", query=None):
    """COLD, every light condition in the training runs, two choices of the rooms left out of the map.

    split: a key of cold2.splits: the rooms that are not in the map (their frames are the new frames).
    setting: "1" one run (the reference), "all" every training run, "all_notmap" every training run plus one more
      output, "not in the map", trained on images of other places (cold2.notmap_sessions: another part of the
      building and another laboratory). Those images are in no query. Key "extra_classes" is 1 then and the
      label of those images is the number of keyframes.
    query: a held-out run of the standard path (labels by pose, as in cold_protocol), or a run of the extended
      path (cold2.extended_sessions), which crosses the mapped rooms on another trajectory. There the labels are
      (key "stratum"):
        on_route     known: a keyframe within known_radius_m and heading_deg
        off_route    known: in a mapped room, a keyframe position within new_radius_m, but not on_route
        far          excluded: in a mapped room but more than new_radius_m from every keyframe (a part of the
                     room that the map run never visited)
        new_left     new: in a room left out of the map by the split, more than new_radius_m from every keyframe
        new_other    new: in a room that only the extended path visits, more than new_radius_m from every keyframe
        band         excluded: in a room outside the map but within new_radius_m of a keyframe (doorways)
    """
    c2, base = cfg["cold2"], cfg["cold"]
    views = "all" if setting == "all_notmap" else str(setting)
    c = dict(base, reference=c2["reference"], rooms_not_mapped=c2["splits"][split],
             train_sessions={"1": [c2["reference"]], "all": c2["train_sessions"]},
             heldout_sessions=c2["heldout_sessions"] + c2["extended_sessions"])
    query = query or c2["heldout_sessions"][0]
    if query in c2["notmap_sessions"]:
        raise SystemExit(f"error: {query} gives the images of the class 'not in the map'. It cannot be a query.")
    p = cold_protocol(cfg, views, query, c=c)
    p["name"] = f"cold2_{split}_{setting}_{query}"
    n_kf = len(p["keyframes"])
    if query in c2["extended_sessions"]:
        on = p["revisit"] == 1
        mapped = np.isin(p["query_room"], sorted(set(p["keyframe_room"])))
        close = p["nearest_m"] <= c["new_radius_m"]
        left = np.isin(p["query_room"], c["rooms_not_mapped"])
        st = np.where(on, "on_route", np.where(mapped & close, "off_route", np.where(mapped, "far", np.where(
            close, "band", np.where(left, "new_left", "new_other")))))
        p["stratum"] = st
        p["revisit"] = np.where(np.isin(st, ["on_route", "off_route"]), 1, np.where(np.isin(st, ["new_left", "new_other"]), 0, -1))
        p["excluded"] = {k: int((st == k).sum()) for k in ("far", "band")}
    p["extra_classes"] = 0
    if setting == "all_notmap":
        root = os.path.join(HERE, cfg["data"]["cold"])
        p["notmap_images"] = []
        for s in c2["notmap_sessions"]:
            run = read_cold(f"{root}/{s}")
            pick = np.linspace(0, len(run["paths"]) - 1, n_kf).round().astype(int)     # as many as keyframes, evenly spaced
            p["notmap_images"] += [run["paths"][i] for i in pick]
            p["train_session"] += [s] * len(pick)
            p["views_found"][s] = len(pick)
        p["train_images"] = p["train_images"] + p["notmap_images"]
        p["train_labels"] = np.concatenate([p["train_labels"], np.full(len(p["notmap_images"]), n_kf)])
        p["extra_classes"] = 1
    return p


def stlucia_mv_protocol(cfg, split="A", query=None):
    """St Lucia, several views per keyframe: every traverse is in training, parts of each are held out.

    The route of the reference traverse is cut into segments of segment_m. Per split:
      not in the map   segments removed from training in every traverse. No keyframes there. Frames there are NEW.
      held out         every other segment is removed from training in ONE traverse (they take turns) and stays
                       in the other three. Frames of that traverse there are KNOWN: the place is in the map,
                       this drive through it was never seen.
    Keyframes: one every keyframe_spacing_m of the reference traverse (GPS position), outside the segments not in
    the map. Only stlucia_mv.route_m of the route is used: after it the drive goes again over its first 600 m. A traverse gives a keyframe one training image, its frame nearest to the keyframe within
    known_radius_m and heading_deg, unless the keyframe's segment is held out for that traverse.
    Query (one traverse): its held-out frames and its frames in the segments not in the map. Labels (key "revisit"):
      known (1)      held-out frame with a keyframe within known_radius_m and heading_deg
      new (0)        frame in a segment not in the map with no keyframe within new_radius_m
      excluded (-1)  the rest: closer than edge_guard_m to a training image of the same traverse, or in the band
    Key "chunk": the frames of one query come in separate pieces of the drive; the 5-frame mean stays inside one.
    """
    c, s = cfg["stlucia"], cfg["stlucia_mv"]
    root, trav = os.path.join(HERE, cfg["data"]["stlucia"]), list(s["traverses"])
    query = query or trav[0]
    if query not in trav:
        raise SystemExit(f"error: {query} is not one of stlucia_mv.traverses in config.yaml")
    sp, (lo, hi), seg_m = s["splits"][split], s["route_m"], s["segment_m"]
    R = read_frames_csv(f"{root}/{s['reference']}")
    T = {t: read_frames_csv(f"{root}/{t}") for t in trav}
    rxy = metres(R["lat"], R["lon"], R["lat"][0], R["lon"][0])
    n_seg = int((hi - lo) // seg_m)
    notmap = set(sp["not_in_map"])
    mapped = [j for j in range(n_seg) if j not in notmap]
    held = {t: {j for i, j in enumerate(mapped) if (i + sp["rotation"]) % len(trav) == trav.index(t)} for t in trav}
    seg_of = lambda dist: np.where((dist >= lo) & (dist < lo + n_seg * seg_m), ((dist - lo) // seg_m).astype(int), -1)
    kf, last = [], -np.inf
    for i in np.flatnonzero((R["dist"] >= lo) & (R["dist"] < hi)):
        if R["dist"][i] - last >= c["keyframe_spacing_m"]:
            kf.append(i)
            last = R["dist"][i]
    kf = np.array([i for i in kf if seg_of(R["dist"][[i]])[0] in mapped])
    kseg = seg_of(R["dist"][kf])

    xy, seg, train_of = {}, {}, {}
    for t in trav:                                       # where each frame is on the reference route, and its training use
        xy[t] = metres(T[t]["lat"], T[t]["lon"], R["lat"][0], R["lon"][0])
        d = np.linalg.norm(xy[t][:, None] - rxy[None], axis=2)
        turn = np.abs((T[t]["heading"][:, None] - R["heading"][None] + 180) % 360 - 180)
        same_pass = np.abs(T[t]["dist"][:, None] - R["dist"][None]) <= s["pass_window_m"]   # the route passes some roads twice
        d = np.where((turn <= c["heading_deg"]) & same_pass, d, np.inf)
        on = d.min(1) <= c["known_radius_m"]
        seg[t] = np.where(on, seg_of(R["dist"][d.argmin(1)]), -1)
        usable = np.array([j in mapped and j not in held[t] for j in seg[t]])
        dk = np.linalg.norm(xy[t][:, None] - rxy[kf][None], axis=2)
        tk = np.abs((T[t]["heading"][:, None] - R["heading"][kf][None] + 180) % 360 - 180)
        dk = np.where((tk <= c["heading_deg"]) & usable[:, None], dk, np.inf)
        ok = (dk.min(0) <= c["known_radius_m"]) & ~np.isin(kseg, list(held[t]))
        train_of[t] = np.where(ok, dk.argmin(0), -1)     # per keyframe: the frame of this traverse, or -1
    keep = np.array([any(train_of[t][k] >= 0 for t in trav) for k in range(len(kf))])
    kf, kseg = kf[keep], kseg[keep]
    train_of = {t: v[keep] for t, v in train_of.items()}
    images, labels, sessions = [], [], []
    for t in trav:
        for k in np.flatnonzero(train_of[t] >= 0):
            images.append(T[t]["paths"][train_of[t][k]]); labels.append(int(k)); sessions.append(t)
    first = {}
    for f, k in zip(images, labels):
        first.setdefault(k, f)

    q, qxy = T[query], xy[query]
    own = train_of[query][train_of[query] >= 0]
    d_own = np.linalg.norm(qxy[:, None] - qxy[own][None], axis=2).min(1) if len(own) else np.full(len(qxy), np.inf)
    d = np.linalg.norm(qxy[:, None] - rxy[kf][None], axis=2)
    turn = np.abs((q["heading"][:, None] - R["heading"][kf][None] + 180) % 360 - 180)
    match = (d <= c["known_radius_m"]) & (turn <= c["heading_deg"])
    in_held, in_notmap = np.isin(seg[query], list(held[query])), np.isin(seg[query], list(notmap))
    known = in_held & match.any(1) & (d_own >= s["edge_guard_m"])
    new = in_notmap & (d.min(1) > c["new_radius_m"])
    sel = np.flatnonzero(in_held | in_notmap)
    revisit = np.where(known, 1, np.where(new, 0, -1))[sel]
    truth = np.where(known, np.where(match, d, np.inf).argmin(1), -1)[sel]
    chunk = np.concatenate([[0], np.cumsum(np.diff(sel) > 1)]) if len(sel) else np.array([], int)
    return {"name": f"stlucia_mv_{split}_{query}", "keyframes": [first[k] for k in range(len(kf))],
            "queries": [q["paths"][i] for i in sel], "revisit": revisit, "truth": truth, "chunk": chunk,
            "nearest": d.argmin(1)[sel], "nearest_m": d.min(1)[sel], "xy": qxy[sel], "keyframe_xy": rxy[kf],
            "keyframe_segment": kseg, "query_segment": seg[query][sel], "query_kind": np.where(in_held, "held_out", "not_in_map")[sel],
            "own_train_m": d_own[sel], "segments": {"count": n_seg, "not_in_map": sorted(notmap), "held_out": {t: sorted(v) for t, v in held.items()}},
            "train_images": images, "train_labels": labels, "train_session": sessions,
            "train_xy": np.array([xy[t][train_of[t][k]] for t in trav for k in np.flatnonzero(train_of[t] >= 0)]),
            "views_found": {t: int((train_of[t] >= 0).sum()) for t in trav}, "traverses": trav,
            "excluded": {"edge": int((in_held & ~known)[sel].sum()), "band": int((in_notmap & ~new)[sel].sum())}}


def folder_protocol(source):
    """A plain folder or video with no labels: the run is logged but not scored."""
    return {"name": os.path.splitext(os.path.basename(source.rstrip("/")))[0], "keyframes": [],
            "queries": source, "revisit": None, "truth": None}


def get_protocol(cfg, dataset, fold="A", query=None, seq="06", source=None, guard=True, views="1"):
    if dataset == "cold":
        return cold_protocol(cfg, views, query)
    if dataset == "cold2":                              # fold: the split of the rooms, views: the setting
        return cold2_protocol(cfg, fold, views, query)
    if dataset == "gardens":
        return gardens_protocol(cfg, fold, query or "day_right")
    if dataset == "stlucia":
        return stlucia_protocol(cfg, fold, query)
    if dataset == "stlucia_mv":                         # fold: the split of the route segments
        return stlucia_mv_protocol(cfg, fold, query)
    if dataset == "kitti":
        return kitti_protocol(cfg, seq, guard)
    if dataset == "folder":
        return folder_protocol(source)
    raise ValueError(f"unknown dataset {dataset}")


# ---------- the draft's training recipe ----------
def draft_recipe():
    """Functions and constants of gate.py, loaded without running its experiment.

    gate.py is the script behind the draft's numbers. Its functions (augment,
    soft_labels, dataset, build, fit, center, smooth, gate_metrics, recall,
    patch_norm) are taken from the file as they are, so new scripts cannot drift
    from the recipe.
    """
    src = open(os.path.join(HERE, "gate.py")).read()
    consts = {"H", "W", "BIG_H", "BIG_W", "STEPS_FLOAT", "STEPS_QAT", "SMOOTH"}
    body = []
    for node in ast.parse(src).body:
        names = {t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)}
        names |= {e.id for t in getattr(node, "targets", []) if isinstance(t, ast.Tuple) for e in t.elts}
        env = isinstance(node, ast.Assign) and "TF_CPP_MIN_LOG_LEVEL" in ast.unparse(node)
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or env or (names and names <= consts):
            body.append(node)
    ns = {}
    exec(compile(ast.Module(body, []), "gate.py", "exec"), ns)
    return types.SimpleNamespace(**{k: v for k, v in ns.items() if not k.startswith("__")})


# ---------- one model, two backends ----------
class BoardError(RuntimeError):
    """A problem with the physical board that the user can act on. Scripts print it without a stack trace."""


class Gate:
    """The converted model on the physical board if one is found, else on the software backend."""

    def __init__(self, fbz, backend="auto", map_mode="AllNps"):
        import akida
        self.akida, self.fbz = akida, fbz
        self.sha256 = hashlib.sha256(open(fbz, "rb").read()).hexdigest()
        self.model = akida.Model(fbz)
        self.device, self.notes, self.power_meter = None, [], "not measured: needs the board"
        if not hasattr(akida.MapMode, map_mode):
            raise BoardError(f"config.yaml board: map_mode is '{map_mode}', expected AllNps, HwPr or Minimal")
        try:
            devices = akida.devices() if backend in ("auto", "board") else []
        except Exception as e:
            raise BoardError(f"akida.devices() failed ({e}). Check the driver with: python check_board.py")
        if backend == "board" and not devices:
            raise BoardError("backend 'board' requested but akida.devices() found no device. Run: python check_board.py "
                             "(driver loaded? /dev/akida* readable?). Use --backend software for a dry run.")
        if devices:
            self.device = devices[0]
            if self.device.soc is None:
                self.power_meter = "power meter not available on this device (device.soc is None)"
            else:
                try:
                    self.device.soc.power_measurement_enabled = True
                    self.power_meter = "available"
                except Exception as e:
                    self.power_meter = f"power meter could not be enabled ({e})"
            if self.power_meter != "available":
                self.notes.append(self.power_meter + ": the run continues, energy will say 'not measured'")
            try:
                self.model.map(self.device, mode=getattr(akida.MapMode, map_mode))
            except Exception as e:
                raise BoardError(f"the model could not be mapped to the device with MapMode.{map_mode}: {e}")
        self.backend = "board" if self.device is not None else "software"
        self.map_mode = map_mode if self.device is not None else None
        h, w, _ = self.model.input_shape
        self.width, self.height = w, h
        self.outputs = self.model.output_shape[-1]

    def potentials(self, x):
        """x: (n, height, width, 3) uint8. Returns the (n, outputs) output potentials."""
        return self.model.predict(x).reshape(len(x), -1)

    def software_potentials(self, x):
        """The same model on the software backend, for the agreement check."""
        return self.akida.Model(self.fbz).predict(x).reshape(len(x), -1)

    def board_stats(self):
        """Speed and power of the last inference batch on the board. None on the software backend."""
        if self.device is None:
            return None
        s = self.model.statistics
        out = {"device_version": str(self.device.version), "fps": float(s.fps), "map_mode": self.map_mode,
               "power_meter": self.power_meter}
        if self.power_meter == "available":
            try:
                # BrainChip's documentation: the statistics include the board's floor power.
                out["energy_mJ_per_frame"] = float(s.energy)
                out["floor_power_mW"] = float(self.device.soc.power_meter.floor)
                out["energy_above_floor_mJ_per_frame"] = out["energy_mJ_per_frame"] - out["floor_power_mW"] / out["fps"]
                out["powers"] = str(s.powers)
            except Exception as e:
                for k in ("energy_mJ_per_frame", "floor_power_mW", "energy_above_floor_mJ_per_frame"):
                    out.pop(k, None)
                out["power_meter"] = f"the power meter gave no reading ({e})"
        return out

    def idle_power(self, seconds):
        """Board only: power with the model mapped and nothing running, read before the first inference."""
        if self.device is None:
            return None
        out = {"seconds": seconds, "power_meter": self.power_meter}
        if self.power_meter != "available":
            return out
        try:
            self.power_events()                                  # drop the readings that were pending
            time.sleep(seconds)
            p = [v for _, v in self.power_events()]
            out["samples"] = len(p)
            out["mean_power_mW"] = float(np.mean(p)) if p else None
            out["floor_power_mW"] = float(self.device.soc.power_meter.floor)   # the meter's own floor value
        except Exception as e:
            out["power_meter"] = f"the power meter gave no idle reading ({e})"
        return out

    def power_events(self):
        """Pending power readings (timestamp, mW) from the board's meter. Empty on the software backend."""
        if self.device is None or self.power_meter != "available":
            return []
        try:
            return [(int(e.ts), float(e.power)) for e in self.device.soc.power_meter.events()]
        except Exception:
            return []


def processors(fbz_or_model, mode="Minimal"):
    """Neural processors and passes a model needs on the AKD1000 device model."""
    import akida, contextlib, io
    m = akida.Model(fbz_or_model) if isinstance(fbz_or_model, str) else fbz_or_model
    m.map(akida.AKD1000(), mode=getattr(akida.MapMode, mode))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.summary()
    row = [l.split() for l in buf.getvalue().splitlines() if l.strip().startswith("[")][0]
    return {"processors": int(row[-3]), "sequences": int(row[-5]), "of": len(akida.AKD1000().mesh.nps)}
