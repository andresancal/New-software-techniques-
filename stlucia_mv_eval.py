"""St Lucia, several views per keyframe: the converted Akida gate against SAD and HOG with the same training views.

Every traverse is in training; the query of a traverse is its held-out frames (known places, this drive never seen)
and its frames in the segments that are in no training image (new). Protocol: gatelib.stlucia_mv_protocol.
Mapped framing: the gate fires on a LOW score. The 5-frame mean stays inside one piece of the drive.

Usage: python stlucia_mv_eval.py [--seeds 0 1 2]
Reads runs/v3/stlucia_mv_<split>/seed<k>/gate.fbz. Writes runs/v3/stlucia_mv/results.md, results.json, scores_<split>.npz.
"""
import argparse, json, os
import numpy as np
import gatelib as gl
import evalproto as ev
import other_gates as og
import akida

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
a = ap.parse_args()
cfg = gl.load_config()
g, fr, s = cfg["gate"], cfg["framing"], cfg["stlucia_mv"]
runs = os.path.join(gl.HERE, "runs/v3")
out = f"{runs}/stlucia_mv"
os.makedirs(out, exist_ok=True)
TRAV, POOL = list(s["traverses"]), "all traverses pooled"
hhmm = lambda t: t[-4:-2] + ":" + t[-2:]
ROWS, NAME = ["akida", "sad", "hog"], {"akida": "Akida gate", "sad": "SAD", "hog": "HOG"}
res, chip, not_run, fit_fail = {}, {}, [], []


def smooth(score, chunk):
    """5-frame causal mean inside each piece of the drive."""
    return np.concatenate([ev.smooth(score[chunk == c], g["smooth_frames"]) for c in np.unique(chunk)])


def measure(mean, lab, pred=None, truth=None):
    thr = ev.fire_threshold(mean, lab, fr["detected"])
    m = {"auroc": ev.auroc_new(mean, lab), "interval95": list(ev.auroc_interval(mean, lab)),
         "false_wake_rate_oracle": ev.fire_rates(mean, lab, thr)["false_wake_rate"]}
    if pred is not None:
        ok = (lab == 1) & (truth >= 0)
        m["recall1_within_2"] = float((np.abs(pred[ok] - truth[ok]) <= g["recall_tolerance"]).mean())
    return m


for split in s["splits"]:
    res[split] = {r: {} for r in ROWS}
    protos = {t: gl.stlucia_mv_protocol(cfg, split, t) for t in TRAV}
    p0 = protos[TRAV[0]]
    lab_tr = np.asarray(p0["train_labels"])
    x = {t: gl.load_inputs(p["queries"], 96, 64) for t, p in protos.items()}
    saved = {}

    def add(row, score_of, pred_of):
        """One call = one run (seed): per traverse, the score and the predicted keyframe of every query frame."""
        ms, ls = [], []
        for t, p in protos.items():
            mean = smooth(score_of[t], p["chunk"])
            res[split][row].setdefault(t, []).append(measure(mean, p["revisit"], pred_of[t], p["truth"]))
            saved[f"{row}/{len(res[split][row][t]) - 1}/{t}"] = np.float32(score_of[t])
            ms.append(mean); ls.append(p["revisit"])
        res[split][row].setdefault(POOL, []).append(measure(np.concatenate(ms), np.concatenate(ls)))

    for k in a.seeds:
        d = f"{runs}/stlucia_mv_{split}/seed{k}"
        if not os.path.exists(f"{d}/gate.fbz"):
            not_run.append(f"split {split}, seed {k}")
            continue
        model = akida.Model(f"{d}/gate.fbz")
        pot = {t: model.predict(x[t]).reshape(len(x[t]), -1) for t in protos}
        add("akida", {t: v.max(1) for t, v in pot.items()}, {t: v.argmax(1) for t, v in pot.items()})
        r = json.load(open(f"{d}/train_report.json"))
        t_ = r["training"]
        chip[f"{split}/{k}"] = {
            "keyframes": r["keyframes"], "training_images": r["training_images"], "steps_float": r["steps_float"], "steps_qat": r["steps_qat"],
            "fit_minimal": r["fit_minimal"], "akida_vs_keras_correlation": r["akida_vs_keras_output_correlation"],
            "akida_vs_keras_top1": r["akida_vs_keras_top1_agreement"], "own_keyframes_within_2": t_["own_keyframes"]["akida"]["top1_within_2"],
            "own_training_images": t_.get("own_training_images"), "loss_float": t_["loss_per_epoch_float"], "loss_qat": t_["loss_per_epoch_qat"],
            "train_seconds": r["train_seconds"]}
        if "error" in r["fit_minimal"]:
            fit_fail.append(f"split {split}, seed {k}: {r['fit_minimal']['error']}")
    for key, cls in (("sad", og.Sad), ("hog", og.Hog)):         # the same training views as the network: best match over all of them
        gate = cls().fit(p0["train_images"])
        sp = {t: gate.score(p["queries"]) for t, p in protos.items()}
        add(key, {t: v[0] for t, v in sp.items()}, {t: lab_tr[v[1]] for t, v in sp.items()})
    np.savez_compressed(f"{out}/scores_{split}.npz", **saved)
    print(f"split {split} done", flush=True)

# ---------- report ----------
def cell(runs_):
    au = [m["auroc"] for m in runs_]
    lo, hi = min(m["interval95"][0] for m in runs_), max(m["interval95"][1] for m in runs_)
    fw = np.mean([m["false_wake_rate_oracle"] for m in runs_])
    mid = f"{np.mean(au):.2f} ({min(au):.2f}-{max(au):.2f})" if len(runs_) > 1 else f"{au[0]:.2f}"
    return f"{mid} [{lo:.2f}-{hi:.2f}], {fw:.2f}"


def envelope(runs_):
    return min(m["interval95"][0] for m in runs_), max(m["interval95"][1] for m in runs_)


def verdict(a_, b_):
    (al, ah), (bl, bh) = envelope(a_), envelope(b_)
    return "above" if al > bh else "BELOW" if ah < bl else "no"


labels = json.load(open(f"{out}/labels.json")) if os.path.exists(f"{out}/labels.json") else {}
L = [f"St Lucia, 10 September 2009, traverses {', '.join(hhmm(t) for t in TRAV)}. Software backend, mapped framing: the gate fires on a LOW score.",
     "Every traverse is in training. Query of a traverse: its held-out frames (known place, this drive never seen) and its frames in the",
     "segments that are in no training image (new). SAD and HOG use the same training images as the network (best match over all views).",
     "Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over seeds],",
     "then the false-wake rate at 90% of the new frames detected with the ORACLE threshold (set on the scored frames)."]
verdicts = {}
for split in s["splits"]:
    sp = s["splits"][split]
    L += ["", f"## Split {split}: segments not in the map {sp['not_in_map']}", "",
          "| Gate | Runs | " + " | ".join(hhmm(t) for t in TRAV) + f" | {POOL} |", "|---|---|" + "---|" * (len(TRAV) + 1)]
    if labels:
        q = labels[split]["queries"]
        L.append("| frames: known / new | | " + " | ".join(f"{q[t]['known']} / {q[t]['new']}" for t in TRAV) + " | "
                 + f"{sum(q[t]['known'] for t in TRAV)} / {sum(q[t]['new'] for t in TRAV)} |")
    for row in ROWS:
        r = res[split][row]
        if r:
            L.append(f"| {NAME[row]} | {len(r[POOL])} | " + " | ".join(cell(r[c]) for c in TRAV + [POOL]) + " |")
    L += ["", "Recall@1 within 2 keyframes on the known frames (mean over seeds):", "", "| Gate | " + " | ".join(hhmm(t) for t in TRAV) + " |",
          "|---|" + "---|" * len(TRAV)]
    for row in ROWS:
        r = res[split][row]
        if r:
            L.append(f"| {NAME[row]} | " + " | ".join(f"{np.mean([m['recall1_within_2'] for m in r[t]]):.2f}" for t in TRAV) + " |")
    if res[split]["akida"]:
        verdicts[split] = {c: {b: verdict(res[split]["akida"][c], res[split][b][c]) for b in ("sad", "hog")} for c in TRAV + [POOL]}
        L += ["", "Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no): "
              + "; ".join(f"{hhmm(c) if c in TRAV else c}: SAD {v['sad']}, HOG {v['hog']}" for c, v in verdicts[split].items())]

if chip:
    L += ["", "## The trained models", "",
          "Fit on the AKD1000 device model (MapMode.Minimal); agreement of the Akida model with the 4-bit Keras model on the query frames of the 08:45 traverse;",
          "accuracy of the Akida model on its own training images as seen at inference (keyframe within 2).", "",
          "| Split | Seed | Keyframes | Images | Steps float + QAT | Processors of 78 | Akida vs Keras: correlation / top-1 | All training images within 2 | "
          "Loss float first -> last | Loss QAT first -> last | Minutes |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in chip.items():
        split, k = key.split("/")
        fit = str(r["fit_minimal"]["processors"]) if "processors" in r["fit_minimal"] else "DOES NOT MAP"
        o = r["own_training_images"] or {}
        L.append(f"| {split} | {k} | {r['keyframes']} | {r['training_images']} | {r['steps_float']} + {r['steps_qat']} | {fit} | "
                 f"{r['akida_vs_keras_correlation']:.4f} / {r['akida_vs_keras_top1']:.3f} | {o.get('keyframe_top1_within_2', float('nan')):.2f} | "
                 f"{r['loss_float'][0]:.2f} -> {r['loss_float'][-1]:.2f} | {r['loss_qat'][0]:.2f} -> {r['loss_qat'][-1]:.2f} | {r['train_seconds'] / 60:.0f} |")
if fit_fail:
    L += ["", "MODELS THAT DO NOT MAP ON THE AKD1000 DEVICE MODEL: " + "; ".join(fit_fail)]
if not_run:
    L += ["", "Not run (no trained model found): " + "; ".join(not_run)]
L += ["", "Not run here: the pretrained gate, the VPRTempo-style gate, SALAD, a class 'not in the map', the calibrated threshold, energy, the board."]
open(f"{out}/results.md", "w").write("\n".join(L) + "\n")
json.dump({"settings": s, "results": res, "verdict": verdicts, "chip": chip, "not_run": not_run}, open(f"{out}/results.json", "w"), indent=1)
print("\n".join(L))
