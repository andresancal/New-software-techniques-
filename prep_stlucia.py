"""St Lucia Multiple Times of Day: from one video and one GPS file per traverse to labelled frames.

The data is not in the repo. get_stlucia.sh downloads one traverse at a time, runs this script on it
and deletes the video.

One folder per traverse, named after the traverse, each with one video and one GPS text file:
  data/stlucia/100909_0845/webcam_video.avi
  data/stlucia/100909_0845/fGPS.txt
  data/stlucia/100909_1410/webcam_video.avi
  data/stlucia/100909_1410/fGPS.txt
Any video name (.avi .mp4 .mov .mkv) works. The GPS file is fGPS.txt if present, else the only .txt or .csv.
Frames are stored once, reduced to stlucia.store_size (320x240: every gate, the 224x224 pretrained one
and SALAD at 126x126 included, needs less than that and resizes from this copy).

Usage:
  python prep_stlucia.py                 every traverse folder found: writes <traverse>/frames/*.jpg and frames.csv
  python prep_stlucia.py --traverse 100909_0845 100909_1410
  python prep_stlucia.py --check         label counts for every fold and query, and contact sheets in runs/label_check/

The GPS file is read without assuming its layout: the latitude and longitude columns are found by
their values (config: stlucia.gps_columns to set them by hand), and the lines are matched to video
frames by a frame-number column, a time column, one line per frame, or evenly over the video, in
that order. The script prints which one it used and stops if the result is not a plausible drive.
"""
import argparse, csv, glob, os, re
import numpy as np
from PIL import Image, ImageDraw
import gatelib as gl

ap = argparse.ArgumentParser()
ap.add_argument("--traverse", nargs="+", help="folder names under data/stlucia (default: all)")
ap.add_argument("--check", action="store_true", help="labels and contact sheets, after the frames are extracted")
ap.add_argument("--force", action="store_true", help="extract again even if frames.csv exists")
ap.add_argument("--delete-video", action="store_true", help="delete the video once its frames are written (saves disk)")
a = ap.parse_args()
cfg = gl.load_config()
c = cfg["stlucia"]
root = os.path.join(gl.HERE, cfg["data"]["stlucia"])
PLACE = (f"Expected one folder per traverse, for example:\n  {root}/{c['keyframe_traverse']}/webcam_video.avi\n"
         f"  {root}/{c['keyframe_traverse']}/fGPS.txt\nSee the README, section \"St Lucia\".")


def one_file(folder, exts, what):
    found = sorted(f for f in glob.glob(f"{folder}/*") if f.lower().endswith(exts) and os.path.basename(f) != "frames.csv")
    if [f for f in found if os.path.basename(f) == "fGPS.txt"]:        # the dataset's own "GPS point for each frame" file
        found = [f for f in found if os.path.basename(f) == "fGPS.txt"]
    if len(found) != 1:
        raise SystemExit(f"error: {folder} must hold exactly one {what} ({', '.join(exts)}), found {len(found)}: "
                         f"{[os.path.basename(f) for f in found]}")
    return found[0]


def read_gps(path, n_video, fps):
    """Latitude and longitude for every video frame. Returns (lat, lon, text saying what was assumed)."""
    lines = [l.strip() for l in open(path, errors="replace") if l.strip()]
    rows = [[float(v) for v in re.split(r"[,;\s]+", l) if re.fullmatch(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", v)] for l in lines]
    width = max(set(map(len, rows)), key=list(map(len, rows)).count)
    t = np.array([r for r in rows if len(r) == width])
    show = "First lines of the file:\n  " + "\n  ".join(lines[:4])
    if width < 2 or len(t) < 10:
        raise SystemExit(f"error: {path} does not look like a GPS log (need at least 2 numbers per line, 10 lines).\n{show}")
    if c["gps_columns"] != "auto":
        la, lo = c["gps_columns"]
    else:   # a coordinate column: inside +-180, not whole numbers, moves by less than 1 degree but does move
        cand = [j for j in range(width) if np.abs(t[:, j]).max() <= 180 and 1e-6 < t[:, j].std() < 1
                and np.abs(t[:, j] - np.round(t[:, j])).max() > 1e-6]
        if len(cand) != 2:
            raise SystemExit(f"error: cannot tell which columns of {path} are latitude and longitude "
                             f"({len(cand)} candidates among {width} columns). Set stlucia.gps_columns in config.yaml.\n{show}")
        la, lo = cand if abs(t[:, cand[0]].mean()) <= 90 else cand[::-1]
        if abs(t[:, lo].mean()) <= 90 < abs(t[:, la].mean()):
            la, lo = lo, la
    lat, lon, n = t[:, la], t[:, lo], len(t)
    rest = [j for j in range(width) if j not in (la, lo)]
    rising = lambda j: np.all(np.diff(t[:, j]) > 0)
    whole = lambda j: np.abs(t[:, j] - np.round(t[:, j])).max() < 1e-6
    frame_col = [j for j in rest if rising(j) and whole(j) and 0.9 * n_video <= t[-1, j] <= 1.02 * n_video]
    time_col = [j for j in rest if rising(j) and 0.9 <= (t[-1, j] - t[0, j]) * fps / n_video <= 1.1]
    if frame_col:
        at, how = t[:, frame_col[0]] - (1 if t[0, frame_col[0]] >= 1 else 0), f"column {frame_col[0]} is the video frame number"
    elif time_col:
        at, how = (t[:, time_col[0]] - t[0, time_col[0]]) * fps, f"column {time_col[0]} is the time in seconds"
    elif abs(n - n_video) <= 0.02 * n_video:
        at, how = np.arange(n, dtype=float), "one line per video frame"
    else:
        at = np.linspace(0, n_video - 1, n)
        how = f"ASSUMED evenly spread over the video: {n} lines for {n_video} frames, one line every {n_video / n:.2f} frames"
    # a 1 Hz receiver repeats each fix for many frames: keep the first frame of each fix and interpolate between them
    xy = gl.metres(lat, lon, lat[0], lon[0])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.01])
    keep[-1] = True
    f = np.arange(n_video, dtype=float)
    return (np.interp(f, at[keep], lat[keep]), np.interp(f, at[keep], lon[keep]),
            f"{os.path.basename(path)}: {n} lines, latitude = column {la}, longitude = column {lo}, {how}")


def track(lat, lon, fps):
    """Distance travelled and heading per video frame, and a plausibility check."""
    xy = gl.metres(lat, lon, lat[0], lon[0])
    step = np.concatenate([[0.0], np.linalg.norm(np.diff(xy, axis=0), axis=1)])
    dist = np.cumsum(step)
    k = max(1, int(fps))                                    # heading over about one second of travel
    ahead = xy[np.minimum(np.arange(len(xy)) + k, len(xy) - 1)] - xy[np.maximum(np.arange(len(xy)) - k, 0)]
    heading = np.degrees(np.arctan2(ahead[:, 0], ahead[:, 1])) % 360
    moving = np.linalg.norm(ahead, axis=1) > 1.0            # standing still: keep the last heading
    last = np.maximum.accumulate(np.where(moving, np.arange(len(xy)), 0))
    heading = heading[last]
    kmh = step * fps * 3.6
    sec = np.add.reduceat(step, np.arange(0, len(step), k)) * 3.6 * fps / k     # speed over one-second windows
    info = f"{dist[-1] / 1000:.2f} km, median speed while moving {np.median(sec[sec > 3]) if (sec > 3).any() else 0:.0f} km/h, " \
           f"fastest second {sec.max():.0f} km/h"
    ok = 0.3 <= dist[-1] / 1000 <= 40 and (sec > 3).any() and 5 <= np.median(sec[sec > 3]) <= 110 and sec.max() <= 200
    return dist, heading, info, ok


def extract(name):
    import cv2
    folder = f"{root}/{name}"
    if os.path.exists(f"{folder}/frames.csv") and not a.force:
        print(f"{name}: frames.csv exists, skipped (--force to extract again)")
        return
    video, gps = one_file(folder, gl.VIDEO_EXT, "video"), one_file(folder, (".txt", ".csv"), "GPS text file")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"error: cannot open the video {video}")
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_file = cap.get(cv2.CAP_PROP_FPS)
    print(f"{name}: {os.path.basename(video)}, {n_video} frames, {fps_file:.1f} fps in the file header, "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    if abs(fps_file - c["video_fps"]) > 1:
        print(f"  note: config.yaml says video_fps {c['video_fps']} (the capture rate in the dataset's frame_log.txt); "
              "it is used for speeds, headings and time columns only")
    lat, lon, how = read_gps(gps, n_video, c["video_fps"])
    dist, heading, info, ok = track(lat, lon, c["video_fps"])
    print(f"  {how}\n  track: {info}")
    if not ok:
        raise SystemExit(f"error: {name}: this is not a plausible drive, so the GPS file was probably read wrongly. "
                         "Nothing was written. Check the lines above, set stlucia.gps_columns or video_fps in config.yaml.")
    lo_m, hi_m = c["route_m"]
    want = [i for i in range(0, n_video, c["frame_stride"]) if lo_m <= dist[i] <= hi_m]
    if len(want) < 50:
        raise SystemExit(f"error: {name}: only {len(want)} frames inside route_m {c['route_m']}")
    os.makedirs(f"{folder}/frames", exist_ok=True)
    rows, wanted, i = [], set(want), 0
    while i <= want[-1]:
        ok_, bgr = cap.read()
        if not ok_:
            break
        if i in wanted:
            fn = f"{i:06d}.jpg"
            if c.get("store_size"):                         # one reduced copy: every gate resizes from it
                bgr = cv2.resize(bgr, tuple(c["store_size"]), interpolation=cv2.INTER_AREA)
            Image.fromarray(bgr[:, :, ::-1]).save(f"{folder}/frames/{fn}", quality=90)
            rows.append({"file": fn, "video_frame": i, "lat": f"{lat[i]:.7f}", "lon": f"{lon[i]:.7f}",
                         "dist_m": f"{dist[i]:.2f}", "heading_deg": f"{heading[i]:.1f}"})
        i += 1
    cap.release()
    if len(rows) < len(want):
        print(f"  note: the video ended at frame {i}, before the last wanted frame {want[-1]} (frame count in the header: {n_video})")
    with open(f"{folder}/frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    size = "x".join(map(str, c["store_size"])) if c.get("store_size") else "full size"
    mb = sum(os.path.getsize(f"{folder}/frames/{r['file']}") for r in rows) / 1e6
    print(f"  wrote {len(rows)} frames ({lo_m}-{hi_m} m of the route, every {c['frame_stride']} video frames, {size}, {mb:.0f} MB) to {folder}/frames")
    if a.delete_video:
        os.remove(video)
        print(f"  deleted {os.path.basename(video)}")


def check():
    out = os.path.join(gl.HERE, "runs/label_check")
    os.makedirs(out, exist_ok=True)
    queries = [q for q in c["query_traverses"] if os.path.exists(f"{root}/{q}/frames.csv")]
    missing = [q for q in c["query_traverses"] if q not in queries]
    if missing:
        print("query traverses in config.yaml without extracted frames (not run):", ", ".join(missing))
    if not queries:
        raise SystemExit(f"error: no query traverse is extracted. {PLACE}")
    print("| Fold | Query | Keyframes | Query frames | Known | New | Excluded: band | Excluded: heading | Median distance of a known frame to its keyframe |")
    print("|---|---|---|---|---|---|---|---|---|")
    for fold in c["folds"]:
        for q in queries:
            p = gl.stlucia_protocol(cfg, fold, q)
            lab = p["revisit"]
            near = np.median(p["nearest_m"][lab == 1]) if (lab == 1).any() else float("nan")
            print(f"| {fold} | {q} | {len(p['keyframes'])} | {len(lab)} | {(lab == 1).sum()} | {(lab == 0).sum()} | "
                  f"{p['excluded']['band']} | {p['excluded']['heading']} | {near:.1f} m |")
            if not (lab == 1).any() or not (lab == 0).any():
                print(f"  WARNING: fold {fold}, query {q} has no known or no new frames: it cannot be scored. Check route_m and folds.")
                continue
            # contact sheet: query frame above its keyframe for 8 known frames, then 4 new frames above their nearest keyframe
            W, H = 240, 180
            pick = list(np.flatnonzero(lab == 1)[np.linspace(0, (lab == 1).sum() - 1, 8).astype(int)]) + \
                   list(np.flatnonzero(lab == 0)[np.linspace(0, (lab == 0).sum() - 1, 4).astype(int)])
            sheet = Image.new("RGB", (len(pick) * (W + 4) + 4, 2 * (H + 16) + 6), "white")
            dr = ImageDraw.Draw(sheet)
            for j, i in enumerate(pick):
                k = p["truth"][i] if lab[i] == 1 else p["nearest"][i]
                sheet.paste(Image.open(p["queries"][i]).convert("RGB").resize((W, H)), (4 + j * (W + 4), 16))
                sheet.paste(Image.open(p["keyframes"][k]).convert("RGB").resize((W, H)), (4 + j * (W + 4), H + 32))
                dr.text((4 + j * (W + 4), 2), f"{'KNOWN' if lab[i] == 1 else 'NEW'} query {i}", fill="black")
                dr.text((4 + j * (W + 4), H + 18), f"keyframe {k}, {p['nearest_m'][i]:.0f} m", fill="black")
            sheet.save(f"{out}/stlucia_{fold}_{q}.png")
    print(f"contact sheets: {out}/stlucia_<fold>_<query>.png  (top: query frame, bottom: its keyframe; the 8 KNOWN pairs "
          "must show the same place, the 4 NEW ones must not)")


if a.check:
    check()
else:
    names = a.traverse or sorted(os.path.basename(d) for d in glob.glob(f"{root}/*") if os.path.isdir(d))
    if not a.traverse:                                      # a folder with neither frames nor a video is not a traverse
        other = [n for n in names if not os.path.exists(f"{root}/{n}/frames.csv")
                 and not [f for f in glob.glob(f"{root}/{n}/*") if f.lower().endswith(gl.VIDEO_EXT)]]
        for n in other:
            print(f"{n}: no video and no frames.csv, skipped")
        names = [n for n in names if n not in other]
    if not names:
        raise SystemExit(f"error: no traverse folder in {root}. {PLACE}")
    for name in names:
        if not os.path.isdir(f"{root}/{name}"):
            raise SystemExit(f"error: {root}/{name} not found. {PLACE}")
        extract(name)
    if c["keyframe_traverse"] not in names and not os.path.exists(f"{root}/{c['keyframe_traverse']}/frames.csv"):
        print(f"note: the keyframe traverse {c['keyframe_traverse']} (config.yaml, stlucia.keyframe_traverse) is not among them")
    print("next: python prep_stlucia.py --check")
