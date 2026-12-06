"""All gates on one KITTI sequence, in both framings, with the corrected labels.

Usage: python mapped_eval.py --seq 06 [--seeds 0 1 2] [--no-timing]

Reads the Akida models in runs/v2/kitti_<seq>/seed<k>/gate.fbz (train_gate.py --seed k), the
pretrained edge models in runs/v2/kitti_<seq>/pretrained_<size>/gate_edge.fbz (gate_pretrained.py)
and, for sequence 06, the SALAD descriptors saved by salad_measure.py at 126x126.

Writes to runs/v2/kitti_<seq>/:
  scores/<gate>.json        scores, best keyframes and labels per gate and seed
  mapped_framing.md/json    the gate fires on a LOW score: new location against known location
  draft_framing.md          the draft's revisit framing, with the corrected labels and the first labels
"""
import argparse, glob, json, os
import numpy as np
import gatelib as gl
import evalproto as ev
import other_gates as og
import triggers as tg

ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="06")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--no-timing", action="store_true")
a = ap.parse_args()

cfg = gl.load_config()
g, fr = cfg["gate"], cfg["framing"]
out = os.path.join(gl.HERE, f"runs/v2/kitti_{a.seq}")
os.makedirs(f"{out}/scores", exist_ok=True)
proto = gl.kitti_protocol(cfg, a.seq)                    # corrected labels
first = gl.kitti_protocol(cfg, a.seq, guard=False)       # labels of the first version, for comparison
lab = proto["revisit"]
steps = np.concatenate([[0.0], np.linalg.norm(np.diff(proto["xy"], axis=0), axis=1)])

# ---------- the gates ----------
gates = []                                               # (group, gate object, seed)
for k in a.seeds:
    f = f"{out}/seed{k}/gate.fbz"
    if os.path.exists(f):
        gates.append(("akida", gl.AkidaGate(f, f"akida_seed{k}"), k))
gates += [("sad", og.Sad(), None), ("lowres_hog", og.Hog(), None)]
gates += [("vprtempo", og.Tempo(k), k) for k in a.seeds]
for f in sorted(glob.glob(f"{out}/pretrained_*/gate_edge.fbz")):
    size = f.split("pretrained_")[1].split("/")[0]
    gates.append((f"akida_pretrained_{size}", gl.AkidaGate(f, f"akida_pretrained_{size}",
                  f"Akida gate, pretrained backbone + on-chip learning, {size}x{size}"), None))

results = {}
for group, gate, seed in gates:
    scores, pred = gate.fit(proto["keyframes"]).score(proto["queries"])
    ms = None if a.no_timing else og.ms_per_frame(gate, proto["queries"])
    results.setdefault(group, {"label": gate.label, "runs": []})["runs"].append(
        {"seed": seed, "scores": scores, "pred": pred, "cpu_ms_per_frame": ms})
salad = os.path.join(gl.HERE, f"runs/v1/salad_126_kitti_{a.seq}_cpu/descriptors.npz")
if os.path.exists(salad):
    st = og.Stored(salad)
    scores, pred = st.scores_for(proto)
    results[st.key] = {"label": st.label, "runs": [{"seed": None, "scores": scores, "pred": pred, "cpu_ms_per_frame": None}]}

# ---------- score every run in both framings ----------
for group, r in results.items():
    for run in r["runs"]:
        s, p = run["scores"], run["pred"]
        mean = ev.smooth(s, g["smooth_frames"])
        m = ev.evaluate_mapped(s, lab, g["smooth_frames"], fr["detected"], fr["calibration_part"])
        reasons = tg.replay(mean, m["oracle"]["threshold"], tg.make_trigger(cfg, True), steps)
        rel = np.array([x == "relocalize" for x in reasons])
        m["relocalize"] = {"wakes": int(rel.sum()), "on_known_frames": int((rel & (lab == 1)).sum()),
                           "on_new_frames": int((rel & (lab == 0)).sum()), "on_excluded_frames": int((rel & (lab == -1)).sum()),
                           "trigger": cfg["relocalize"]["trigger"], "distance_m": cfg["relocalize"]["distance_m"],
                           "metres_in_stream": float(steps.sum())}
        m["wake_fraction_this_stream"] = {"new_or_changed": float(np.mean([x == "new_or_changed" for x in reasons])),
                                          "relocalize": float(rel.mean())}
        run["mapped"] = m
        run["draft"] = ev.evaluate(s, lab, p, proto["truth"], g["smooth_frames"], g["revisits_caught"], g["recall_tolerance"])
        run["draft_first_labels"] = ev.evaluate(s, first["revisit"], p, first["truth"], g["smooth_frames"],
                                                g["revisits_caught"], g["recall_tolerance"])
        name = group if run["seed"] is None or group.startswith("akida_pre") else f"{group}_seed{run['seed']}"
        ev.save_scores(f"{out}/scores/{name}.json", r["label"], proto, s, p, {"seed": run["seed"]})


def agg(runs, get):
    """mean and (min-max) over seeds."""
    v = [get(r) for r in runs]
    if any(x is None for x in v):
        return "n/a"
    return f"{np.mean(v):.2f}" if len(v) == 1 else f"{np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})"


def interval(runs):
    lo = min(r["mapped"]["auroc_interval95"][0] for r in runs)
    hi = max(r["mapped"]["auroc_interval95"][1] for r in runs)
    return f"{lo:.2f}-{hi:.2f}"


order = sorted(results, key=lambda k: -np.mean([r["mapped"]["auroc"] for r in results[k]["runs"]]))
counts = f"known {int((lab == 1).sum())}, new {int((lab == 0).sum())}, excluded {int((lab == -1).sum())} " \
         f"(boundary {proto['excluded']['boundary']}, guard {proto['excluded']['guard']}, band {proto['excluded']['band']})"

# mapped-facility framing
L = [f"KITTI {a.seq}, software backend. Query frames: {counts}. {len(proto['keyframes'])} keyframes.",
     "The gate fires on a LOW score. Positive: new location. Negative: known location.",
     "Values with a range are the mean over seeds (min-max). The interval is a block-bootstrap 95% interval of the AUROC;"
     " for gates with seeds it is the envelope over the seeds.", "",
     "| Gate | Seeds | AUROC | 95% interval | False wakes at 90% detected (oracle threshold) |"
     " Calibrated threshold: detected / false wakes on the other 70% | CPU ms per frame |", "|---|---|---|---|---|---|---|"]
for k in order:
    R = results[k]["runs"]
    cal = "n/a"
    if all(r["mapped"]["calibrated"]["threshold"] is not None for r in R):
        cal = agg(R, lambda r: r["mapped"]["calibrated"]["test"]["detected"]) + " / " + \
              agg(R, lambda r: r["mapped"]["calibrated"]["test"]["false_wake_rate"])
    ms = "not timed" if R[0]["cpu_ms_per_frame"] is None else f"{np.mean([r['cpu_ms_per_frame'] for r in R]):.2f}"
    L.append(f"| {results[k]['label']} | {len(R)} | {agg(R, lambda r: r['mapped']['auroc'])} | {interval(R)} | "
             f"{agg(R, lambda r: r['mapped']['oracle']['false_wake_rate'])} | {cal} | {ms} |")
L += ["", "Wake fraction w = p_new * TPR + (1 - p_new) * FPR at the 90%-detected point, when a share p_new of the stream is new.",
      "Relocalization wakes are extra: the distance trigger "
      f"({cfg['relocalize']['distance_m']} m) on this stream's poses, {steps.sum():.0f} m long.", "",
      "| Gate | " + " | ".join(f"w at p_new={p}" for p in ev.P_NEW) + " | Relocalization wakes (on known / new / excluded frames) |",
      "|---|" + "---|" * (len(ev.P_NEW) + 1)]
for k in order:
    R = results[k]["runs"]
    w = [agg(R, lambda r, p=p: r["mapped"]["wake_fraction_by_p_new"][str(p)]) for p in ev.P_NEW]
    rl = R[0]["mapped"]["relocalize"]
    L.append(f"| {results[k]['label']} | " + " | ".join(w) +
             f" | {rl['wakes']} ({rl['on_known_frames']} / {rl['on_new_frames']} / {rl['on_excluded_frames']}) |")
L += ["", "Energy per detected event: not measured for any gate (needs the board and the GPU)."]
open(f"{out}/mapped_framing.md", "w").write("\n".join(L) + "\n")

# draft framing, corrected labels next to the first labels
fl = first["revisit"]
D = [f"KITTI {a.seq}, software backend, DRAFT FRAMING (the gate fires on a HIGH score: revisit against new frame).",
     f"Corrected labels: {counts}.",
     f"First labels: known {int((fl == 1).sum())}, new {int((fl == 0).sum())}, excluded {int((fl == -1).sum())}.",
     "Each cell: corrected labels [first labels]. AUROC is on the 5-frame mean.", "",
     "| Gate | Seeds | AUROC | False wakes at 90% of revisits (oracle threshold) | Recall@1 within 2 |", "|---|---|---|---|---|"]
rec = "recall1_within_%d" % g["recall_tolerance"]
for k in order:
    R = results[k]["runs"]
    cell = lambda key: f"{agg(R, lambda r: r['draft'][key])} [{agg(R, lambda r: r['draft_first_labels'][key])}]"
    D.append(f"| {results[k]['label']} | {len(R)} | {cell('auroc')} | {cell('false_wake_rate_at_90')} | {cell(rec)} |")
open(f"{out}/draft_framing.md", "w").write("\n".join(D) + "\n")

clean = {k: {"label": v["label"], "runs": [{kk: vv for kk, vv in r.items() if kk not in ("scores", "pred")}
                                           for r in v["runs"]]} for k, v in results.items()}
json.dump({"sequence": a.seq, "counts": counts, "gates": clean}, open(f"{out}/mapped_framing.json", "w"), indent=1)
print("\n".join(L), "\n")
print("\n".join(D))
