"""COLD, several real views per keyframe: does a small CNN trained from scratch hold up on a run it never saw?

Keyframes: poses of one cloudy run inside the mapped rooms. Training settings (config.yaml, cold.train_sessions):
"1" one cloudy run, "2" one cloudy and one night run, "all" three cloudy and three night runs. The held-out runs are
sunny: a condition that is in no training setting. They are never used for training or tuning.
SAD and HOG get the same images as the network of the same setting: every view of every keyframe is a reference
and the score is the best match over all of them.

Usage: python cold_eval.py [--seeds 0 1 2] [--runs runs/v2]
Before it: python prep_cold.py --check, then for V in 1 2 all and K in 0 1 2:
  python train_gate.py --dataset cold --views V --seed K --out runs/v2/cold_vV/seedK
(bash run_cold.sh does all of it.) Writes <runs>/cold/multiview.md and .json and the scores in <runs>/cold/scores/.
"""
import argparse, json, os
import numpy as np
import gatelib as gl
import evalproto as ev
import other_gates as og

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--runs", default="runs/v2")
a = ap.parse_args()
cfg = gl.load_config()
g, fr, c = cfg["gate"], cfg["framing"], cfg["cold"]
runs = os.path.join(gl.HERE, a.runs)
root = os.path.join(gl.HERE, cfg["data"]["cold"])
held = [q for q in c["heldout_sessions"] if os.path.exists(f"{root}/{q}/frames.csv")]
out = f"{runs}/cold"
os.makedirs(f"{out}/scores", exist_ok=True)
GATES = {"akida": "Akida gate, 96x64, trained from scratch", "sad": og.Sad.label, "lowres_hog": og.Hog.label}
POOL = "all held-out runs"
res, chip, not_run = {}, {}, []           # res[views][gate][query] = list of runs (one per seed)


def measure(mean, lab, pred=None, truth=None):
    """mean: scores after the 5-frame mean. AUROC of new against known, interval, false wakes at the oracle threshold."""
    o = ev.fire_rates(mean, lab, ev.fire_threshold(mean, lab, fr["detected"]))
    m = {"auroc": ev.auroc_new(mean, lab), "interval95": list(ev.auroc_interval(mean, lab)), "false_wake_rate_oracle": o["false_wake_rate"]}
    if pred is not None:
        known = lab == 1
        m["recall1_within_2"] = float((np.abs(pred[known] - truth[known]) <= g["recall_tolerance"]).mean())
    return m


for v in c["train_sessions"]:
    protos = {q: gl.cold_protocol(cfg, v, q) for q in held}
    p0 = protos[held[0]]
    labels = p0["train_labels"]
    gates = []
    for k in a.seeds:
        d = f"{runs}/cold_v{v}/seed{k}"
        if os.path.exists(f"{d}/gate.fbz"):
            gates.append(("akida", gl.AkidaGate(f"{d}/gate.fbz"), None))
            r = json.load(open(f"{d}/train_report.json"))
            chip[f"{v}/seed{k}"] = {"training_images": r["training_images"], "processors_minimal": r["fit_minimal"],
                                    "akida_vs_keras_correlation": r["akida_vs_keras_output_correlation"],
                                    "akida_vs_keras_top1": r["akida_vs_keras_top1_agreement"],
                                    "own_keyframes_within_2": r["training"]["own_keyframes"]["akida"]["top1_within_2"],
                                    "loss_float": [r["training"]["loss_per_epoch_float"][0], r["training"]["loss_per_epoch_float"][-1]],
                                    "loss_qat": [r["training"]["loss_per_epoch_qat"][0], r["training"]["loss_per_epoch_qat"][-1]],
                                    "loss_finite": r["training"]["loss_finite"], "train_seconds": r["train_seconds"]}
        else:
            not_run.append(f"Akida gate, views {v}, seed {k}")
    gates += [("sad", og.Sad().fit(p0["train_images"]), labels), ("lowres_hog", og.Hog().fit(p0["train_images"]), labels)]
    res[v] = {name: {} for name in GATES}
    for name, gate, ref_label in gates:
        pooled_m, pooled_l = [], []
        for q, proto in protos.items():
            lab = proto["revisit"]
            s, pred = gate.score(proto["queries"])
            pred = pred if ref_label is None else ref_label[pred]          # reference image -> its keyframe
            mean = ev.smooth(s, g["smooth_frames"])
            res[v][name].setdefault(q, []).append(measure(mean, lab, pred, proto["truth"]))
            ev.save_scores(f"{out}/scores/v{v}_{q}_{name}_{len(res[v][name][q]) - 1}.json", GATES[name], proto, s, pred)
            pooled_m.append(mean)
            pooled_l.append(lab)
        res[v][name].setdefault(POOL, []).append(measure(np.concatenate(pooled_m), np.concatenate(pooled_l)))

res = {v: {k: r for k, r in gs.items() if r} for v, gs in res.items()}
cols = held + [POOL]
interval = lambda rs: (min(r["interval95"][0] for r in rs), max(r["interval95"][1] for r in rs))


def cell(rs):
    au, fw = [r["auroc"] for r in rs], [r["false_wake_rate_oracle"] for r in rs]
    lo, hi = interval(rs)
    return f"{np.mean(au):.2f}" + (f" ({min(au):.2f}-{max(au):.2f})" if len(au) > 1 else "") + f" [{lo:.2f}-{hi:.2f}], {np.mean(fw):.2f}"


p_all = gl.cold_protocol(cfg, "all", held[0])
counts = {q: {k: int((gl.cold_protocol(cfg, "1", q)["revisit"] == x).sum()) for k, x in (("known", 1), ("new", 0), ("excluded", -1))} for q in held}
L = [f"COLD-Freiburg, part A, standard path. Keyframes: {len(p_all['keyframes'])} poses of {c['reference']} in the mapped rooms "
     f"(not mapped: {', '.join(c['rooms_not_mapped'])}). Software backend, mapped framing.",
     f"Held-out runs (sunny, never used for training or tuning): {', '.join(held)}. The gate fires on a LOW score.",
     "Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over",
     "seeds], then the false-wake rate at 90% detected with the ORACLE threshold. The last column pools the held-out runs.", "",
     "| Views per keyframe | Gate | Runs | " + " | ".join(q[5:] if q != POOL else q for q in cols) + " |", "|---|---|---|" + "---|" * len(cols),
     "| | frames: known / new / excluded | | " + " | ".join("{known} / {new} / {excluded}".format(**counts[q]) for q in held) + " | "
     + " / ".join(str(sum(counts[q][k] for q in held)) for k in ("known", "new", "excluded")) + " |"]
for v, gs in res.items():
    n_img = len(gl.cold_protocol(cfg, v, held[0])["train_images"])
    for name, r in gs.items():
        L.append(f"| {v} ({len(c['train_sessions'][v])} runs, {n_img} images) | {GATES[name]} | {len(r[POOL])} | " + " | ".join(cell(r[q]) for q in cols) + " |")

verdict, help_ = {}, {}
if all("akida" in gs for gs in res.values()):
    L += ["", "Akida gate above the other gate with separate intervals (same views for both):", ""]
    for v, gs in res.items():
        verdict[v] = {q: {b: bool(interval(gs["akida"][q])[0] > interval(gs[b][q])[1]) for b in ("sad", "lowres_hog")} for q in cols}
        below = {q: {b: bool(interval(gs["akida"][q])[1] < interval(gs[b][q])[0]) for b in ("sad", "lowres_hog")} for q in cols}
        L.append(f"- views {v}: " + "; ".join(
            f"{q[5:] if q != POOL else q}: SAD {'yes' if verdict[v][q]['sad'] else 'BELOW' if below[q]['sad'] else 'no'}, "
            f"HOG {'yes' if verdict[v][q]['lowres_hog'] else 'BELOW' if below[q]['lowres_hog'] else 'no'}" for q in cols))
    first, last = list(res)[0], list(res)[-1]
    L += ["", f"What more views change (pooled held-out runs, views {last} minus views {first}):", ""]
    for name in GATES:
        if name in res[first] and name in res[last]:
            a1, a2 = res[first][name][POOL], res[last][name][POOL]
            diff = float(np.mean([r["auroc"] for r in a2]) - np.mean([r["auroc"] for r in a1]))
            sep = interval(a2)[0] > interval(a1)[1]
            help_[name] = {"auroc_first": float(np.mean([r["auroc"] for r in a1])), "auroc_last": float(np.mean([r["auroc"] for r in a2])),
                           "difference": diff, "separate_intervals": bool(sep)}
            L.append(f"- {GATES[name]}: {help_[name]['auroc_first']:.2f} -> {help_[name]['auroc_last']:.2f} ({diff:+.2f}), "
                     f"intervals {'separate' if sep else 'overlap'}")
L += ["", "Recall@1 within 2 keyframes on the known frames (the keyframe the gate names; mean over seeds, per held-out run):", "",
      "| Views per keyframe | Gate | " + " | ".join(q[5:] for q in held) + " |", "|---|---|" + "---|" * len(held)]
for v, gs in res.items():
    for name, r in gs.items():
        L.append(f"| {v} | {GATES[name]} | " + " | ".join(f"{np.mean([x['recall1_within_2'] for x in r[q]]):.2f}" for q in held) + " |")
if chip:
    L += ["", "The trained models on the chip side (software backend; AKD1000 device model for the fit):", "",
          "| Views | Seed | Training images | Processors (Minimal) of 78 | Akida vs Keras 4-bit: correlation / top-1 | Own keyframes within 2 | Loss float, QAT (first -> last epoch) | Training time |",
          "|---|---|---|---|---|---|---|---|"]
    for key, r in chip.items():
        v, k = key.split("/seed")
        L.append(f"| {v} | {k} | {r['training_images']} | {r['processors_minimal']['processors']} | {r['akida_vs_keras_correlation']:.4f} / "
                 f"{r['akida_vs_keras_top1']:.3f} | {r['own_keyframes_within_2']:.2f} | {r['loss_float'][0]:.2f} -> {r['loss_float'][1]:.2f}, "
                 f"{r['loss_qat'][0]:.2f} -> {r['loss_qat'][1]:.2f} | {r['train_seconds'] / 60:.1f} min |")
if not_run:
    L += ["", "Not run (model file missing): " + "; ".join(not_run) + "."]
L += ["", "Not run on COLD: the pretrained gate (left out on purpose), the VPRTempo-style gate, SALAD, the calibrated threshold, energy."]
open(f"{out}/multiview.md", "w").write("\n".join(L) + "\n")
json.dump({"settings": c, "held_out": held, "counts": counts, "results": res, "akida_above": verdict, "more_views": help_, "chip": chip},
          open(f"{out}/multiview.json", "w"), indent=1)
print("\n".join(L))
