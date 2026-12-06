"""GardensPoint Walking in the mapped framing: same route, seen from the other side of the path.

Keyframes come from day_left (fold A: locations 0-99, fold B: locations 100-199, as in the draft).
The query is the whole of day_right (the day case) or night_right (the HARD case: a night traverse,
on which the draft's gate already failed). A query frame is known if its location is in the fold.

Usage: python gardens_eval.py [--queries day_right night_right] [--seeds 0 1 2]

Before it, for each fold F in A, B (README, GardensPoint section):
  python train_gate.py --dataset gardens --fold F --seed K --out runs/v2/gardens_F/seedK        K = 0, 1, 2
  python gate_pretrained.py --dataset gardens --fold F --out runs/v2/gardens_F/pretrained_224_rK  K = 1, 2, 3
The pretrained gate has no seed, so its three runs are repeats. Gates whose files are missing are
left out of the table and listed as not run.

Writes runs/v2/gardens/<query>_mapped.md and .json, and the scores in runs/v2/gardens/scores/.
"""
import argparse, glob, json, os
import numpy as np
import gatelib as gl
import evalproto as ev
import other_gates as og

ap = argparse.ArgumentParser()
ap.add_argument("--queries", nargs="+", default=["day_right", "night_right"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
a = ap.parse_args()
cfg = gl.load_config()
g, fr = cfg["gate"], cfg["framing"]
FOLDS = list(cfg["gardens"]["folds"])
out = os.path.join(gl.HERE, "runs/v2/gardens")
os.makedirs(f"{out}/scores", exist_ok=True)
PRE = "Akida gate, pretrained backbone + on-chip learning, 224x224 (repeats, no seed)"
DRAFT = "Akida gate, the draft's saved model (one run)"
ORDER = ["akida", "akida_draft", "sad", "lowres_hog", "vprtempo", "akida_pretrained_224"]


def gates_for(fold):
    """(group, label, gate object) for every gate whose files exist."""
    d = f"{gl.HERE}/runs/v2/gardens_{fold}"
    out_ = [("akida", "Akida gate, 96x64, trained from scratch", gl.AkidaGate(f"{d}/seed{k}/gate.fbz"))
            for k in a.seeds if os.path.exists(f"{d}/seed{k}/gate.fbz")]
    out_.append(("akida_draft", DRAFT, gl.AkidaGate(os.path.join(gl.HERE, cfg["models"][f"gardens_{fold}"]))))
    out_ += [("sad", og.Sad.label, og.Sad()), ("lowres_hog", og.Hog.label, og.Hog())]
    out_ += [("vprtempo", og.Tempo.label, og.Tempo(k)) for k in a.seeds]
    out_ += [("akida_pretrained_224", PRE, gl.AkidaGate(f)) for f in sorted(glob.glob(f"{d}/pretrained_224_r*/gate_edge.fbz"))]
    return out_


for query in a.queries:
    res = {}                                               # group -> fold -> list of runs
    for fold in FOLDS:
        proto = gl.gardens_protocol(cfg, fold, query)
        lab = proto["revisit"]
        for group, label, gate in gates_for(fold):
            s, p = gate.fit(proto["keyframes"]).score(proto["queries"])
            m = ev.evaluate_mapped(s, lab, g["smooth_frames"], fr["detected"], fr["calibration_part"])
            dr = ev.evaluate(s, lab, p, proto["truth"], g["smooth_frames"], g["revisits_caught"], g["recall_tolerance"])
            runs = res.setdefault(group, {"label": label, "folds": {}})["folds"].setdefault(fold, [])
            runs.append({"auroc": m["auroc"], "interval95": m["auroc_interval95"], "auroc_single_frame": m["auroc_single_frame"],
                         "false_wake_rate_oracle": m["oracle"]["false_wake_rate"], "threshold_oracle": m["oracle"]["threshold"],
                         "draft_false_wake_rate_at_90": dr["false_wake_rate_at_90"],
                         "recall1_within_2": dr["recall1_within_%d" % g["recall_tolerance"]]})
            ev.save_scores(f"{out}/scores/{query}_{fold}_{group}_{len(runs) - 1}.json", label, proto, s, p)

    def cell(runs, key):
        v = [r[key] for r in runs]
        return f"{np.mean(v):.2f}" if len(v) == 1 else f"{np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})"

    def interval(runs):
        return min(r["interval95"][0] for r in runs), max(r["interval95"][1] for r in runs)

    hard = " THE HARD CASE: night query against day keyframes." if query.startswith("night") else ""
    L = [f"GardensPoint Walking, keyframes day_left, query {query}, software backend, mapped framing.{hard}",
         "The gate fires on a LOW score. Positive: new location (100 frames per fold). Negative: known location (100 frames).",
         "Folds A / B. Values with a range are the mean over seeds or repeats (min-max). The interval is a block-bootstrap 95%",
         "interval of the AUROC (blocks of 20 frames, so only 10 blocks per fold: the intervals are coarse); with several runs it is",
         "the envelope. Thresholds are the oracle ones (set on the scored frames).", "",
         "| Gate | Runs | AUROC, fold A | 95% interval A | AUROC, fold B | 95% interval B | False wakes at 90% detected, A / B |"
         " Recall@1 within 2, A / B |", "|---|---|---|---|---|---|---|---|"]
    for group in [k for k in ORDER if k in res]:
        f = res[group]["folds"]
        ia, ib = interval(f["A"]), interval(f["B"])
        L.append(f"| {res[group]['label']} | {len(f['A'])} | {cell(f['A'], 'auroc')} | {ia[0]:.2f}-{ia[1]:.2f} | {cell(f['B'], 'auroc')} | "
                 f"{ib[0]:.2f}-{ib[1]:.2f} | {cell(f['A'], 'false_wake_rate_oracle')} / {cell(f['B'], 'false_wake_rate_oracle')} | "
                 f"{cell(f['A'], 'recall1_within_2')} / {cell(f['B'], 'recall1_within_2')} |")
    missing = [k for k in ("akida", "akida_pretrained_224") if k not in res]
    verdict = {}
    if "akida" in res:
        for fold in FOLDS:
            lo = interval(res["akida"]["folds"][fold])[0]
            verdict[fold] = {b: bool(lo > interval(res[b]["folds"][fold])[1]) for b in ("sad", "lowres_hog")}
        L += ["", "Akida gate (trained here, 3 seeds) above the other gate with separate intervals: " +
              "; ".join(f"fold {f}: SAD {'yes' if v['sad'] else 'no'}, HOG {'yes' if v['lowres_hog'] else 'no'}" for f, v in verdict.items()) + "."]
    if missing:
        L += ["", "Not run (files missing): " + ", ".join(missing) + "."]
    L += ["", "Low-resolution descriptor distance with SALAD at 126x126: not run on GardensPoint.",
          "Energy per detected event: not measured."]
    open(f"{out}/{query}_mapped.md", "w").write("\n".join(L) + "\n")
    json.dump({"query": query, "gates": res, "akida_above": verdict}, open(f"{out}/{query}_mapped.json", "w"), indent=1)
    print("\n".join(L), "\n")
