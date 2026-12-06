"""St Lucia in the mapped framing: the same route driven again at another time of day.

The data is not in the repo: bash get_stlucia.sh <traverse> ... fetches and reduces it (README, step 13).

Keyframes come from one part (fold) of the keyframe traverse. The query is another traverse of the
same route; a query frame is known if GPS puts it at a keyframe (see gatelib.stlucia_protocol).
One table per fold: gates in rows, query traverses in columns.

Usage: python stlucia_eval.py [--queries T1 T2 ...] [--seeds 0 1 2] [--runs runs/v2]

Before it (README, section "St Lucia", or bash run_stlucia.sh), for each fold F in A, B:
  python train_gate.py --dataset stlucia --fold F --seed K --out runs/v2/stlucia_F/seedK         K = 0, 1, 2
  python gate_pretrained.py --dataset stlucia --fold F --out runs/v2/stlucia_F/pretrained_224_rK   K = 1, 2, 3
Optional, in the GPU environment (.venv-gpu), for each fold F and query traverse Q:
  python salad_measure.py --salad-repo ../salad --dataset stlucia --fold F --query Q --size 126 --device cpu --out runs/v2/stlucia_F/salad_126_Q
Gates whose files are missing are left out of the table and listed as not run.

Writes <runs>/stlucia/mapped.md and .json, and the scores in <runs>/stlucia/scores/.
"""
import argparse, glob, json, os
import numpy as np
import gatelib as gl
import evalproto as ev
import other_gates as og

ap = argparse.ArgumentParser()
ap.add_argument("--queries", nargs="+", default=None)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--runs", default="runs/v2", help="where the trained gates are and where the tables go")
a = ap.parse_args()
cfg = gl.load_config()
g, fr, c = cfg["gate"], cfg["framing"], cfg["stlucia"]
runs = os.path.join(gl.HERE, a.runs)
root = os.path.join(gl.HERE, cfg["data"]["stlucia"])
asked = a.queries or c["query_traverses"]
queries = [q for q in asked if os.path.exists(f"{root}/{q}/frames.csv")]
not_here = [q for q in asked if q not in queries]
if not queries:
    raise SystemExit(f"error: none of the query traverses {asked} is extracted in {root}. Run: python prep_stlucia.py")
out = f"{runs}/stlucia"
os.makedirs(f"{out}/scores", exist_ok=True)
NAMES = {"akida": "Akida gate, 96x64, trained from scratch", "sad": og.Sad.label, "lowres_hog": og.Hog.label,
         "vprtempo": og.Tempo.label, "lowres_salad126": "Low-resolution descriptor distance, SALAD at 126x126",
         "akida_pretrained_224": "Akida gate, pretrained backbone + on-chip learning, 224x224 (repeats, no seed)"}
res = {k: {"label": v, "folds": {}} for k, v in NAMES.items()}       # group -> fold -> query -> list of runs
counts, L = {}, []

for fold in c["folds"]:
    d = f"{runs}/stlucia_{fold}"
    protos = {q: gl.stlucia_protocol(cfg, fold, q) for q in queries}
    kf = protos[queries[0]]["keyframes"]
    gates = [("akida", gl.AkidaGate(f"{d}/seed{k}/gate.fbz")) for k in a.seeds if os.path.exists(f"{d}/seed{k}/gate.fbz")]
    gates += [("sad", og.Sad().fit(kf)), ("lowres_hog", og.Hog().fit(kf))]
    gates += [("vprtempo", og.Tempo(k).fit(kf)) for k in a.seeds]
    gates += [("akida_pretrained_224", gl.AkidaGate(f)) for f in sorted(glob.glob(f"{d}/pretrained_224_r*/gate_edge.fbz"))]
    gates += [("lowres_salad126", None)]                   # descriptors saved by salad_measure.py, one file per query
    for group, gate in gates:
        if hasattr(gate, "model") and gate.model.output_shape[-1] != len(kf):
            raise SystemExit(f"error: a model in {d} has {gate.model.output_shape[-1]} outputs but fold {fold} has {len(kf)} "
                             "keyframes. It was trained with other settings in config.yaml: train it again.")
        for q, proto in protos.items():
            lab = proto["revisit"]
            counts[f"{fold}/{q}"] = {"keyframes": len(kf), "known": int((lab == 1).sum()), "new": int((lab == 0).sum()),
                                     "excluded": int((lab == -1).sum())}
            if group == "lowres_salad126":
                npz = f"{d}/salad_126_{q}/descriptors.npz"
                if not os.path.exists(npz):
                    continue
                s, p = og.Stored(npz).scores_for(proto)
            else:
                s, p = gate.score(proto["queries"])
            m = ev.evaluate_mapped(s, lab, g["smooth_frames"], fr["detected"], fr["calibration_part"])
            dr = ev.evaluate(s, lab, p, proto["truth"], g["smooth_frames"], g["revisits_caught"], g["recall_tolerance"])
            cal = m["calibrated"]
            runs_ = res[group]["folds"].setdefault(fold, {}).setdefault(q, [])
            runs_.append({"auroc": m["auroc"], "interval95": m["auroc_interval95"], "auroc_single_frame": m["auroc_single_frame"],
                          "false_wake_rate_oracle": m["oracle"]["false_wake_rate"], "threshold_oracle": m["oracle"]["threshold"],
                          "calibrated": None if cal.get("threshold") is None else
                          {"threshold": cal["threshold"], "detected": cal["test"]["detected"], "false_wake_rate": cal["test"]["false_wake_rate"]},
                          "recall1_within_2": dr["recall1_within_%d" % g["recall_tolerance"]]})
            ev.save_scores(f"{out}/scores/{fold}_{q}_{group}_{len(runs_) - 1}.json", NAMES[group], proto, s, p)

res = {k: v for k, v in res.items() if v["folds"]}
cells = lambda group, fold, q: res[group]["folds"].get(fold, {}).get(q)
interval = lambda runs_: (min(r["interval95"][0] for r in runs_), max(r["interval95"][1] for r in runs_))


def cell(runs_):
    v, fw = [r["auroc"] for r in runs_], [r["false_wake_rate_oracle"] for r in runs_]
    lo, hi = interval(runs_)
    rng = f" ({min(v):.2f}-{max(v):.2f})" if len(v) > 1 else ""
    return f"{np.mean(v):.2f}{rng} [{lo:.2f}-{hi:.2f}], {np.mean(fw):.2f}"


L = [f"ST LUCIA, keyframes from {c['keyframe_traverse']}, software backend, mapped framing.",
     "The gate fires on a LOW score. Positive: new location. Negative: known location (GPS: a keyframe within "
     f"{c['known_radius_m']:g} m, same heading). New: no keyframe within {c['new_radius_m']:g} m. In between: excluded.",
     "Cell: AUROC, mean over seeds or repeats (min-max) [95% block-bootstrap interval, envelope over the runs], then the",
     "false-wake rate at 90% detected with the ORACLE threshold (set on the scored frames)."]
verdict = {}
for fold in c["folds"]:
    L += ["", f"Fold {fold}: keyframes from {c['folds'][fold][0]}-{c['folds'][fold][1]} m of the route", "",
          "| Gate | Runs | " + " | ".join(f"query {q}" for q in queries) + " |", "|---|---|" + "---|" * len(queries),
          "| frames: known / new / excluded | | " + " | ".join(
              "{known} / {new} / {excluded}".format(**counts[f"{fold}/{q}"]) for q in queries) + " |"]
    for group in res:
        n = max([len(cells(group, fold, q) or []) for q in queries])
        L.append(f"| {res[group]['label']} | {n} | " + " | ".join(cell(cells(group, fold, q)) if cells(group, fold, q) else "not run" for q in queries) + " |")
    if "akida" in res:
        for q in queries:
            lo = interval(res["akida"]["folds"][fold][q])[0]
            verdict[f"{fold}/{q}"] = {b: bool(lo > interval(res[b]["folds"][fold][q])[1]) for b in ("sad", "lowres_hog")}
        L += ["", f"Fold {fold}, Akida gate (trained here) above the other gate with separate intervals: " + "; ".join(
            f"{q}: SAD {'yes' if verdict[f'{fold}/{q}']['sad'] else 'no'}, HOG {'yes' if verdict[f'{fold}/{q}']['lowres_hog'] else 'no'}"
            for q in queries) + "."]
both = [k for k, v in verdict.items() if v["sad"] and v["lowres_hog"]]
if "akida" in res:
    L += ["", "Akida gate above BOTH SAD and HOG with separate intervals (fold/query): " + (", ".join(both) if both else "none") + "."]
missing = [k for k in ("akida", "akida_pretrained_224", "lowres_salad126") if k not in res]
if missing:
    L += ["", "Not run (model files missing): " + ", ".join(missing) + "."]
if not_here:
    L += ["", "Query traverses not run (no extracted frames): " + ", ".join(not_here) + "."]
L += ["", "SALAD at 126x126 runs on a CPU here: only its distances are used, its energy is not measured.",
      "Energy per detected event: not measured."]
open(f"{out}/mapped.md", "w").write("\n".join(L) + "\n")
json.dump({"keyframe_traverse": c["keyframe_traverse"], "queries": queries, "settings": c, "counts": counts, "gates": res,
           "akida_above": verdict, "akida_above_both": both}, open(f"{out}/mapped.json", "w"), indent=1)
print("\n".join(L))
