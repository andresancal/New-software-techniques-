"""Hardware-in-the-loop run of the wake-up gate.

  recorded sequence -> 96x64 frame -> Akida network -> largest output -> 5-frame mean -> decision -> wake descriptor (hook)

The laptop replays a folder of frames or a video at a fixed frame rate, as if it were a camera.
Each frame is resized and sent to the model. The model runs on the AKD1000 if akida.devices()
finds one, and on the software backend otherwise. The same command works in both cases.

Two framings (--framing):
  mapped (default)  The robot works in a mapped facility. The gate fires on a LOW score:
                      "new_or_changed"  the view does not match what is stored
                    and the host adds a second reason, not decided by the gate:
                      "relocalize"      the drift trigger is active and the gate says "known"
                    Known, unchanged and pose trusted: nothing runs.
  draft             The submitted draft: the gate fires on a HIGH score (a revisit). Reason "revisit".

Usage:
  python hil_run.py --dataset kitti --seq 06 --model runs/v2/kitti_06/seed0/gate.fbz --out runs/v2/dry_kitti_06
  python hil_run.py --dataset gardens --fold A --query day_right --oracle-threshold --out runs/v2/dry_gardens_A
  python hil_run.py --dataset cold2 --fold A --views all --query seq1_cloudy3 --model runs/v2/cold2_A_all/seed0/gate.fbz \
                    --oracle-threshold --out runs/v3/dry_cold2_A
  python hil_run.py --dataset gardens --fold A --backend board --threshold-from runs/v2/dry_gardens_A/results.json \
                    --out runs/v2/board_gardens_A          (run_board_all.sh does the four board runs)
  python hil_run.py --dataset folder --source my_video.mp4 --model gate.fbz --threshold 6.3 --out runs/video

Threshold:
  --threshold X                       fixed before the run
  --oracle-threshold                  no calibration split (GardensPoint): the oracle threshold of this run, labelled as such
  --threshold-from <dir>/results.json fixed before the run, taken from an earlier run: the threshold chosen
                                      on the calibration part (first 30% of the frames) of that run
  neither                             chosen after the run on its calibration part (needs labels)

Backend: --backend board stops with a message if no device is found. --backend auto (default) says in capital
letters when it runs on the software backend because no device was found.

On the board, before the first inference, the power is read for board.idle_seconds with the model mapped and
nothing running (the idle floor). Energy per frame is reported with and without that floor.

Writes to --out: frames.csv (per frame: raw score, 5-frame mean, time of the predict() call, and on the board the
power read during that frame), results.json, scores_akida.json, and power.csv on the board (every power reading).
Compare a board run with its software dry run afterwards: python compare_board.py <board dir> <software dir>
"""
import argparse, csv, importlib, json, os, time
import numpy as np
import gatelib as gl
import evalproto as ev
import triggers as tg

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="gardens", choices=["gardens", "kitti", "stlucia", "stlucia_mv", "cold2", "folder"])
ap.add_argument("--fold", default="A", help="gardens, stlucia: the fold; cold2: the split of the rooms; stlucia_mv: the split of the route")
ap.add_argument("--views", default="all", help="cold2: the setting the model was trained with (1, all, all_notmap)")
ap.add_argument("--query", default=None, help="gardens: day_right (default) or night_right; stlucia, stlucia_mv: a traverse name")
ap.add_argument("--seq", default="06")
ap.add_argument("--source", help="folder of frames or video file, with --dataset folder")
ap.add_argument("--model", help="converted Akida model (.fbz)")
ap.add_argument("--backend", default="auto", choices=["auto", "software", "board"])
ap.add_argument("--framing", default="mapped", choices=["mapped", "draft"])
ap.add_argument("--fps", type=float, default=None, help="replay rate, 0 = as fast as possible")
ap.add_argument("--threshold", type=float, default=None)
ap.add_argument("--threshold-from", help="results.json of an earlier run with the same framing")
ap.add_argument("--oracle-threshold", action="store_true",
                help="mapped framing, no --threshold: use the ORACLE threshold of this run (set on the frames it is "
                     "scored on) instead of the calibrated one. For sequences with no calibration split.")
ap.add_argument("--hook", default="hooks:stub", help="module:function called on each wake")
ap.add_argument("--descriptor-mJ", type=float, default=None, help="measured descriptor energy per frame")
ap.add_argument("--salad-results", help="salad_results.json written by salad_measure.py")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = gl.load_config()
g, fr = cfg["gate"], cfg["framing"]
mapped = a.framing == "mapped"
proto = gl.get_protocol(cfg, a.dataset, fold=a.fold, query=a.query, seq=a.seq, source=a.source, views=a.views)
if not a.model and a.dataset != "gardens":
    raise SystemExit("error: --model is required (only GardensPoint has default models, the draft's, in config.yaml)")
model_path = a.model or os.path.join(gl.HERE, cfg["models"][f"gardens_{a.fold}"])
fps = cfg["playback"]["fps"] if a.fps is None else a.fps
thr, thr_source = a.threshold, "given with --threshold"
thr_kind = "given" if thr is not None else None          # given | calibrated | oracle
if a.oracle_threshold and (not mapped or thr is not None or a.threshold_from):
    raise SystemExit("error: --oracle-threshold is for --framing mapped without --threshold and --threshold-from")
if a.threshold_from:
    if not os.path.exists(a.threshold_from):
        raise SystemExit(f"error: {a.threshold_from} not found. Make it first with the software dry run (README, step 9).")
    prev = json.load(open(a.threshold_from))
    if prev["framing"] != a.framing:
        raise SystemExit(f"{a.threshold_from} was made with --framing {prev['framing']}")
    thr = prev["threshold"]
    if thr is None:
        raise SystemExit(f"{a.threshold_from} has no threshold")
    if prev.get("protocol") != proto["name"]:
        raise SystemExit(f"error: {a.threshold_from} is a run of {prev.get('protocol')}, this run is {proto['name']}. "
                         "The threshold must come from the dry run of the same sequence.")
    if prev.get("threshold_kind") == "oracle":
        thr_kind = "oracle"
        thr_source = (f"ORACLE threshold of the {prev['backend']} run {a.threshold_from}: set on the frames of that run to "
                      f"detect {fr['detected']:.0%} of the new frames, no calibration split")
    else:
        thr_kind, thr_source = "calibrated", f"calibration part of {a.threshold_from}"
mod, fn = a.hook.split(":")
hook = getattr(importlib.import_module(mod), fn)
os.makedirs(a.out, exist_ok=True)

if not os.path.exists(model_path):
    raise SystemExit(f"error: model file not found: {model_path}")
try:
    gate = gl.Gate(model_path, a.backend, cfg["board"]["map_mode"])
except gl.BoardError as e:
    raise SystemExit(f"error: {e}")
for note in gate.notes:
    print("note:", note)
if a.threshold_from and prev.get("model_sha256") not in (None, gate.sha256):
    raise SystemExit(f"error: {a.threshold_from} was made with another model file ({prev.get('model')}). "
                     "The threshold must come from the dry run of the same model.")
labels = proto["revisit"] is not None
n_kf, extra = len(proto["keyframes"]), proto.get("extra_classes", 0)
if labels and gate.outputs != n_kf + extra:
    raise SystemExit(f"the model has {gate.outputs} outputs but the protocol stores {n_kf} keyframes"
                     + (f" plus {extra} class 'not in the map'" if extra else "")
                     + (". For cold2, give the setting the model was trained with: --views 1, all or all_notmap" if a.dataset == "cold2" else ""))
score_kind = "largest output" if not extra else "largest keyframe output minus the output 'not in the map'"
xy = proto.get("xy")                                     # odometry for the drift trigger, when the sequence has it
steps = None if xy is None else np.concatenate([[0.0], np.linalg.norm(np.diff(xy, axis=0), axis=1)])
chunk = proto.get("chunk")                               # stlucia_mv: the query is several separate pieces of one drive
new_piece = None if chunk is None else np.concatenate([[False], np.diff(chunk) != 0])
if new_piece is not None and steps is not None:
    steps[new_piece] = 0.0                               # the jump between two pieces is not distance travelled
trigger = tg.make_trigger(cfg, steps is not None) if mapped else tg.NoTrigger()
print(f"backend: {gate.backend}" + (f" ({gate.device.version})" if gate.device else
                                    " -- NO AKIDA DEVICE FOUND: THIS RUN USES THE SOFTWARE BACKEND. For a board run use "
                                    "--backend board, which stops when no device is found." if a.backend == "auto" else ""))
print(f"model: {model_path}  input {gate.width}x{gate.height}  outputs {gate.outputs}")
print(f"sequence: {proto['name']}  framing: {a.framing}  replay at {fps or 'max'} fps  threshold: "
      f"{thr if thr is not None else 'ORACLE, set after the run' if a.oracle_threshold else 'chosen after the run on the calibration part'}"
      + (" (ORACLE threshold of an earlier run)" if thr_kind == "oracle" else ""), flush=True)


def decide(m, i):
    """Wake reason for this frame, or None."""
    if mapped:
        return tg.decide(m, thr, trigger, 0.0 if steps is None else steps[i])
    return "revisit" if m >= thr else None


# ---------- board only: the idle power floor, read before the first inference ----------
idle = gate.idle_power(cfg["board"].get("idle_seconds", 3)) if gate.backend == "board" else None
if idle is not None:
    print("idle before inference:", idle, flush=True)

# ---------- replay ----------
mean = gl.CausalMean(g["smooth_frames"])
rows, inputs, power = [], [], []
start = time.perf_counter()
frames_in = gl.play(proto["queries"])
i = -1
while True:
    i += 1
    if a.limit and i >= a.limit:
        break
    late = 0.0
    if fps:
        due = start + i / fps
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        late = max(0.0, time.perf_counter() - due)
    tr = time.perf_counter()                   # the parts of one frame are timed separately
    try:
        name, img = next(frames_in)
    except StopIteration:
        break
    img.load()                                 # read from disk and decode (a camera would hand over the frame here)
    t0 = time.perf_counter()
    x = gl.to_input(img, gate.width, gate.height)
    t1 = time.perf_counter()
    pot = gate.potentials(x[None])[0]          # one predict() call: on the board this is transfer + chip + read-back
    t2 = time.perf_counter()
    kf_pot = pot[:n_kf] if extra else pot
    score = float(kf_pot.max()) - (float(pot[n_kf]) if extra else 0.0)
    if new_piece is not None and new_piece[i]:
        mean = gl.CausalMean(g["smooth_frames"])  # a new piece of the drive: the 5-frame mean starts again
    m = mean(score)
    reason = None if thr is None else decide(m, i)
    t3 = time.perf_counter()
    hook_ms = None
    if reason:
        th = time.perf_counter()
        hook(i, name, img)
        hook_ms = 1e3 * (time.perf_counter() - th)
    pw = gate.power_events()                   # board: the power readings since the previous frame
    power += [(i, ts, p) for ts, p in pw]
    rows.append({"frame": i, "name": name, "t_s": tr - start, "late_ms": 1e3 * late, "read_ms": 1e3 * (t0 - tr),
                 "resize_ms": 1e3 * (t1 - t0), "infer_ms": 1e3 * (t2 - t1), "logic_ms": 1e3 * (t3 - t2), "score": score, "mean": m, "wake": bool(reason), "reason": reason or "",
                 "pred_keyframe": int(kf_pot.argmax()), "label": int(proto["revisit"][i]) if labels else None,
                 "true_keyframe": int(proto["truth"][i]) if labels else None, "hook_ms": hook_ms,
                 "power_mW": float(np.mean([p for _, p in pw])) if pw else None, "power_samples": len(pw)})
    inputs.append(x)
elapsed = time.perf_counter() - start
n = len(rows)
X = np.stack(inputs)
scores = np.array([r["score"] for r in rows])
means = np.array([r["mean"] for r in rows])
pred = np.array([r["pred_keyframe"] for r in rows])

# ---------- board only: agreement with the software backend, then the power statistics ----------
NEEDS_BOARD = "not measured: needs the board"
agreement, board = NEEDS_BOARD, NEEDS_BOARD
gate_mJ = None
energy = NEEDS_BOARD
if gate.backend == "board":
    replay_power = [p for f, _, p in power]             # the readings taken during the replay, before anything else runs
    hw = np.array([gate.potentials(X[j:j + 1])[0] for j in range(n)])
    sw = gate.software_potentials(X)
    sc = lambda o: o[:, :n_kf].max(1) - o[:, n_kf] if extra else o.max(1)
    agreement = {"top1_agreement": float((hw.argmax(1) == sw.argmax(1)).mean()),
                 "output_correlation": float(np.corrcoef(hw.ravel(), sw.ravel())[0, 1]),
                 "max_abs_difference": float(np.abs(hw - sw).max()),
                 "score_correlation": float(np.corrcoef(sc(hw), sc(sw))[0, 1]),
                 "score_max_abs_difference": float(np.abs(sc(hw) - sc(sw)).max())}
    for _ in range(cfg["board"]["power_repeats"]):      # long enough for the power meter to have samples
        gate.model.predict(X)
    board = gate.board_stats()
    power += [(n, ts, p) for ts, p in gate.power_events()]
    gate_mJ = board.get("energy_mJ_per_frame")           # includes the board's floor power
    if gate_mJ is None:
        print("note: no energy reading from the board (", board.get("power_meter", "power meter not available"), ")")
    energy = ev.board_energy(board, idle, replay_power, n, elapsed)

# ---------- metrics and, without a fixed threshold, the decisions ----------
desc_mJ, desc_src = a.descriptor_mJ, "--descriptor-mJ" if a.descriptor_mJ is not None else ev.NOT_MEASURED
if a.salad_results:
    desc_mJ, desc_src = json.load(open(a.salad_results))["energy_mJ_per_frame"], a.salad_results
metrics = None
scorable = labels and (proto["revisit"][:n] == 1).any() and (proto["revisit"][:n] == 0).any()
if labels and not scorable:
    print("note: the frames played do not contain both known and new frames, so no metrics and no calibrated threshold "
          "(a short --limit run is for checking that the pipeline runs)")
if scorable:
    lab, tr = proto["revisit"][:n], proto["truth"][:n]
    ch = None if chunk is None else chunk[:n]
    draft = ev.evaluate(scores, lab, pred, tr, k=g["smooth_frames"], caught=g["revisits_caught"],
                        tolerance=g["recall_tolerance"], chunk=ch)
    mp = ev.evaluate_mapped(scores, lab, g["smooth_frames"], fr["detected"], fr["calibration_part"], chunk=ch)
    if thr is None:
        if a.oracle_threshold:
            thr, thr_kind = mp["oracle"]["threshold"], "oracle"
            thr_source = (f"ORACLE threshold: set after the run on the frames it is scored on, to detect "
                          f"{fr['detected']:.0%} of the new frames, no calibration split")
        else:
            thr = mp["calibrated"]["threshold"] if mapped else draft["threshold"]
            thr_kind = "calibrated" if mapped else "oracle"
            thr_source = (f"chosen after the run on its first {fr['calibration_part']:.0%} of frames" if mapped
                          else "set after the run to catch 90% of revisits (oracle)")
        if thr is not None:
            for r in rows:                              # decisions with that threshold, after the replay
                reason = decide(r["mean"], r["frame"])
                r["wake"], r["reason"] = bool(reason), reason or ""
                if reason:
                    hook(r["frame"], r["name"], None)
    metrics = {"mapped_framing": mp, "draft_framing": draft}
    ev.save_scores(f"{a.out}/scores_akida.json", f"akida gate ({gate.backend} backend)",
                   {"name": proto["name"], "revisit": lab, "truth": tr}, scores, pred)

reasons = [r["reason"] for r in rows]
wakes = {k: reasons.count(k) for k in ("new_or_changed", "relocalize", "revisit") if reasons.count(k)}
total = sum(wakes.values())
at_threshold = None
if labels and thr is not None:
    lab = proto["revisit"][:n]
    fired = np.array([r["reason"] in ("new_or_changed", "revisit") for r in rows])
    rel = np.array([r["reason"] == "relocalize" for r in rows])
    pos = (lab == 0) if mapped else (lab == 1)
    neg = (lab == 1) if mapped else (lab == 0)
    events = int((fired & pos).sum())
    e = ev.energy_per_detected_revisit(gate_mJ, desc_mJ, n, total, events)
    at_threshold = {"events": int(pos.sum()), "events_detected": events,
                    "detected": float(fired[pos].mean()) if pos.any() else None,
                    "false_wake_rate": float(fired[neg].mean()) if neg.any() else None,
                    "relocalize_wakes": int(rel.sum()), "relocalize_on_known_frames": int((rel & (lab == 1)).sum()),
                    "wake_fraction_w": total / n,
                    "energy_mJ_per_detected_event": ev.NOT_MEASURED if e is None else e,
                    "utility": ev.utility(gate_mJ, desc_mJ, total / n)}
    cut = int(n * fr["calibration_part"])               # the same rates without the frames the threshold may come from
    if thr_kind == "oracle":
        at_threshold["note"] = ("oracle threshold: the detected and false-wake rates at it are not held-out results. "
                                "Use this run for energy, speed and the board-against-software agreement.")
    elif mapped:
        at_threshold["after_calibration_part"] = {
            "frames": n - cut, "events": int(pos[cut:].sum()), "events_detected": int((fired & pos)[cut:].sum()),
            "detected": float(fired[cut:][pos[cut:]].mean()) if pos[cut:].any() else None,
            "false_wake_rate": float(fired[cut:][neg[cut:]].mean()) if neg[cut:].any() else None}

if thr is None:
    thr_source, thr_kind = "no threshold: no wake decisions were made", None
lat = np.array([r["infer_ms"] for r in rows])


def part(key):
    v = np.array([r[key] for r in rows])
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}


results = {
    "protocol": proto["name"], "framing": a.framing, "backend": gate.backend,
    "device_version": str(gate.device.version) if gate.device else None,
    "model": os.path.relpath(model_path, gl.HERE), "model_sha256": gate.sha256,
    "input": [gate.width, gate.height], "frames": n,
    "pieces_of_the_drive": None if chunk is None else int(len(np.unique(chunk[:n]))),   # the 5-frame mean starts again at each
    "fps_target": fps, "fps_achieved": n / elapsed,
    "frames_late": int(sum(r["late_ms"] > 1e3 / fps for r in rows)) if fps else None,
    "latency_ms": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "max": float(lat.max()),
                   "what": "time of one predict() call seen from the host" +
                           ("" if gate.backend == "board" else "; software backend on the host CPU, not the chip")},
    "latency_parts_ms": {"read": part("read_ms"), "resize": part("resize_ms"), "infer": part("infer_ms"),
                         "logic": part("logic_ms"),
                         "what": "read = file read and decode; resize = RGB conversion and bilinear resize on the host; "
                                 "infer = one predict() call (on the board: transfer to the device, chip inference and "
                                 "read-back together, the host cannot split them; the chip's own rate is board.fps); "
                                 "logic = largest output, 5-frame mean and the wake decision; the hook is timed in hook_ms"},
    "score": score_kind,
    "threshold": thr, "threshold_kind": thr_kind, "threshold_source": thr_source,
    "relocalize_trigger": type(trigger).__name__ if mapped else None,
    "wakes": wakes, "hook": {"name": a.hook, "calls": total},
    "at_this_threshold": at_threshold, "metrics": metrics,
    "energy_inputs": {"gate_mJ_per_frame": gate_mJ if gate_mJ is not None else NEEDS_BOARD,
                      "gate_above_floor_mJ_per_frame": board.get("energy_above_floor_mJ_per_frame", NEEDS_BOARD)
                                                       if isinstance(board, dict) else NEEDS_BOARD,
                      "descriptor_mJ_per_frame": desc_mJ if desc_mJ is not None else ev.NOT_MEASURED,
                      "descriptor_source": desc_src},
    "idle_before_inference": idle if idle is not None else NEEDS_BOARD,
    "energy_per_frame": energy,
    "board": board, "board_vs_software": agreement,
}
json.dump(results, open(f"{a.out}/results.json", "w"), indent=1)
with open(f"{a.out}/frames.csv", "w", newline="") as fcsv:
    w = csv.DictWriter(fcsv, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
if power:
    with open(f"{a.out}/power.csv", "w", newline="") as fcsv:
        csv.writer(fcsv).writerows([("after_frame", "timestamp", "power_mW")] + power)

print(f"\n{n} frames in {elapsed:.1f} s ({n / elapsed:.1f} fps), predict() median {np.median(lat):.2f} ms")
lp = results["latency_parts_ms"]
print("median ms per frame: read %.2f, resize %.2f, predict %.2f, host logic %.3f" %
      (lp["read"]["median"], lp["resize"]["median"], lp["infer"]["median"], lp["logic"]["median"]))
if metrics:
    mp = metrics["mapped_framing"]
    print(f"AUROC new-versus-known {mp['auroc']:.2f} (95% interval {mp['auroc_interval95'][0]:.2f}-{mp['auroc_interval95'][1]:.2f}), "
          f"false wakes at 90% detected with the oracle threshold {mp['oracle']['false_wake_rate']:.2f}")
print(f"threshold {thr} ({thr_source})")
print(f"wakes by reason: {wakes or 'none'}  ({total} of {n} frames, w = {total / n:.3f})")
if at_threshold:
    t = at_threshold
    print(f"at this threshold: {t['events_detected']} of {t['events']} events detected, false-wake rate {t['false_wake_rate']}, "
          f"relocalize wakes {t['relocalize_wakes']} ({t['relocalize_on_known_frames']} on known frames)")
    if "note" in t:
        print("  note:", t["note"])
    if "after_calibration_part" in t:
        c = t["after_calibration_part"]
        print(f"  on the {c['frames']} frames after the calibration part: {c['events_detected']} of {c['events']} events detected, "
              f"false-wake rate {c['false_wake_rate']}")
    u = t["utility"]
    print(f"utility criterion Eg < (1 - w) * Ed: Eg = {u['Eg_mJ']}, Ed = {u['Ed_mJ']}, holds = {u['criterion_holds']}")
print("idle before inference:", results["idle_before_inference"])
print("energy per frame, with and without the idle floor:", energy)
print("board statistics:", board)
print("board against software:", agreement)
print("written:", a.out)
