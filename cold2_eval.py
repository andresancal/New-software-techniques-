"""COLD, second protocol: every light condition in the training runs, two splits of the rooms, an extended path.

Settings (3 seeds each, steps scaled with the number of training images):
  1            one image per keyframe (the map run)
  all          every training run (cloudy, night and sunny)
  all_notmap   every training run plus one output "not in the map", trained on images of other places
Queries: one held-out run per light condition (standard path) and two runs of the extended path, which crosses the
mapped rooms on another trajectory and enters rooms the map run never saw. Labels: gatelib.cold2_protocol.

Scores (the gate fires on a LOW score, after the causal 5-frame mean):
  settings 1 and all        the largest output
  all_notmap, margin        the largest keyframe output minus the output "not in the map" (below 0: that class wins)
  all_notmap, keyframes     the largest keyframe output, the extra output is ignored
SAD and HOG get the same images as the network of the same setting. With the class "not in the map" their margin is
the best match over the map images minus the best match over the images of that class.

Usage: python cold2_eval.py [--seeds 0 1 2] [--runs runs/v2]        (bash run_cold2.sh does everything before it)
Writes <runs>/cold2/results.md, results.json, loss_curves.png and scores_<split>.npz.
"""
import argparse, json, os
import numpy as np
import gatelib as gl
import evalproto as ev
import other_gates as og
import akida

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--runs", default="runs/v2")
a = ap.parse_args()
cfg = gl.load_config()
g, fr, c, c2 = cfg["gate"], cfg["framing"], cfg["cold"], cfg["cold2"]
runs = os.path.join(gl.HERE, a.runs)
out = f"{runs}/cold2"
os.makedirs(out, exist_ok=True)
HELD, EXT = c2["heldout_sessions"], c2["extended_sessions"]
POOL, XPOOL = "held-out runs pooled", "extended runs pooled"
COLS = HELD + [POOL] + EXT + [XPOOL]
SETTINGS = ["1", "all", "all_notmap"]
ROWS = {"1": ["akida", "sad", "hog"], "all": ["akida", "sad", "hog"],
        "all_notmap": ["akida_margin", "akida_keyframes", "sad_margin", "hog_margin"]}
NAME = {"akida": "Akida gate", "sad": "SAD", "hog": "HOG", "akida_margin": "Akida gate, margin against 'not in the map'",
        "akida_keyframes": "Akida gate, keyframe outputs only", "sad_margin": "SAD, margin against 'not in the map'",
        "hog_margin": "HOG, margin against 'not in the map'"}
short = lambda q: q.replace("seq1_", "").replace("seq2_", "extended ")
res, chip, not_run, fit_fail = {}, {}, [], []


def measure(mean, lab, pred=None, truth=None, strata=None, margin=False):
    thr = ev.fire_threshold(mean, lab, fr["detected"])
    m = {"auroc": ev.auroc_new(mean, lab), "interval95": list(ev.auroc_interval(mean, lab)),
         "false_wake_rate_oracle": ev.fire_rates(mean, lab, thr)["false_wake_rate"]}
    if pred is not None:
        ok = (lab == 1) & (truth >= 0)
        m["recall1_within_2"] = float((np.abs(pred[ok] - truth[ok]) <= g["recall_tolerance"]).mean())
    if margin:                                  # the fixed rule, no threshold to choose: fire when the class wins
        m["class_rule"] = {"detected": float((mean[lab == 0] < 0).mean()), "false_wake_rate": float((mean[lab == 1] < 0).mean())}
    if strata is not None:                      # extended path: where the false wakes and the detections are
        fire = mean <= thr
        m["fires"] = {k: float(fire[strata == k].mean()) if (strata == k).any() else None
                      for k in ("on_route", "off_route", "new_left", "new_other")}
        for k in ("on_route", "off_route"):     # new frames against one kind of known frame only
            l2 = np.where((lab == 1) & (strata != k), -1, lab)
            m[f"auroc_{k}"] = ev.auroc_new(mean, l2)
            m[f"interval95_{k}"] = list(ev.auroc_interval(mean, l2))
    return m


for split in c2["splits"]:
    res[split] = {s: {r: {} for r in ROWS[s]} for s in SETTINGS}
    protos = {q: gl.cold2_protocol(cfg, split, "all_notmap", q) for q in HELD + EXT}
    n_kf = len(protos[HELD[0]]["keyframes"])
    x = {q: gl.load_inputs(p["queries"], 96, 64) for q, p in protos.items()}
    saved, base = {}, {}

    def add(setting, row, score_of, pred_of, margin=False):
        """score_of, pred_of: per query, score and predicted keyframe of every frame. One call = one run (seed)."""
        pooled = {POOL: ([], [], []), XPOOL: ([], [], [])}
        for q, p in protos.items():
            lab, mean = p["revisit"], ev.smooth(score_of[q], g["smooth_frames"])
            st = p.get("stratum")
            res[split][setting][row].setdefault(q, []).append(measure(mean, lab, pred_of[q], p["truth"], st, margin))
            saved[f"{setting}/{row}/{len(res[split][setting][row][q]) - 1}/{q}"] = np.float32(score_of[q])
            pk = pooled[XPOOL if q in EXT else POOL]
            pk[0].append(mean); pk[1].append(lab); pk[2].append(st)
        for k, (m_, l_, s_) in pooled.items():
            st = np.concatenate(s_) if k == XPOOL else None
            res[split][setting][row].setdefault(k, []).append(measure(np.concatenate(m_), np.concatenate(l_), strata=st, margin=margin))

    for setting in SETTINGS:
        p0 = gl.cold2_protocol(cfg, split, setting, HELD[0])
        lab_tr = np.asarray(p0["train_labels"])
        on_map = lab_tr < n_kf
        map_imgs = [f for f, m in zip(p0["train_images"], on_map) if m]
        for k in a.seeds:
            d = f"{runs}/cold2_{split}_{setting}/seed{k}"
            if not os.path.exists(f"{d}/gate.fbz"):
                not_run.append(f"split {split}, setting {setting}, seed {k}")
                continue
            model = akida.Model(f"{d}/gate.fbz")
            pot = {q: model.predict(x[q]).reshape(len(x[q]), -1) for q in protos}
            pred = {q: v[:, :n_kf].argmax(1) for q, v in pot.items()}
            if setting == "all_notmap":
                add(setting, "akida_margin", {q: v[:, :n_kf].max(1) - v[:, n_kf] for q, v in pot.items()}, pred, margin=True)
                add(setting, "akida_keyframes", {q: v[:, :n_kf].max(1) for q, v in pot.items()}, pred)
            else:
                add(setting, "akida", {q: v.max(1) for q, v in pot.items()}, pred)
            r = json.load(open(f"{d}/train_report.json"))
            t = r["training"]
            chip[f"{split}/{setting}/{k}"] = {
                "training_images": r["training_images"], "outputs": r["outputs"], "steps_float": r["steps_float"], "steps_qat": r["steps_qat"],
                "fit_minimal": r["fit_minimal"], "akida_vs_keras_correlation": r["akida_vs_keras_output_correlation"],
                "akida_vs_keras_top1": r["akida_vs_keras_top1_agreement"], "own_keyframes_within_2": t["own_keyframes"]["akida"]["top1_within_2"],
                "own_training_images": t.get("own_training_images"), "loss_float": t["loss_per_epoch_float"], "loss_qat": t["loss_per_epoch_qat"],
                "loss_finite": t["loss_finite"], "train_seconds": r["train_seconds"]}
            if "error" in r["fit_minimal"]:
                fit_fail.append(f"split {split}, setting {setting}, seed {k}: {r['fit_minimal']['error']}")
        for key, cls in (("sad", og.Sad), ("hog", og.Hog)):
            if setting != "all_notmap":             # with the class, the map images are those of the setting all
                base[key] = {q: cls().fit(map_imgs).score(p["queries"]) for q, p in protos.items()}
            sp = base[key]
            pred = {q: lab_tr[on_map][v[1]] for q, v in sp.items()}             # reference image -> its keyframe
            if setting == "all_notmap":
                other = cls().fit(p0["notmap_images"])
                add(setting, key + "_margin", {q: sp[q][0] - other.score(p["queries"])[0] for q, p in protos.items()}, pred, margin=True)
            else:
                add(setting, key, {q: v[0] for q, v in sp.items()}, pred)
    np.savez_compressed(f"{out}/scores_{split}.npz", **saved)

res = {sp: {s: {r: v for r, v in rows.items() if v} for s, rows in d.items()} for sp, d in res.items()}
env = lambda rs, key="interval95": (min(r[key][0] for r in rs), max(r[key][1] for r in rs))
mean_of = lambda rs, key: float(np.mean([r[key] for r in rs]))


def cell(rs, au="auroc", ci="interval95", fw=True):
    v = [r[au] for r in rs]
    lo, hi = env(rs, ci)
    return f"{np.mean(v):.2f}" + (f" ({min(v):.2f}-{max(v):.2f})" if len(v) > 1 else "") + f" [{lo:.2f}-{hi:.2f}]" + \
        (f", {mean_of(rs, 'false_wake_rate_oracle'):.2f}" if fw else "")


L = ["COLD-Freiburg, part A. Software backend, mapped framing: the gate fires on a LOW score.",
     f"Training runs: {', '.join(short(s) for s in c2['train_sessions'])}. Held-out runs (never used for training or tuning): "
     f"{', '.join(short(s) for s in HELD)}; extended path: {', '.join(short(s) for s in EXT)}.",
     "Cell: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap interval, envelope over seeds],",
     "then the false-wake rate at 90% of the new frames detected with the ORACLE threshold (set on the scored frames).", ""]
verdict, summary = {}, {}
for split, left in c2["splits"].items():
    R = res[split]
    counts = {q: gl.cold2_protocol(cfg, split, "1", q) for q in HELD + EXT}
    n = lambda q, v: int((counts[q]["revisit"] == v).sum())
    L += [f"## Split {split}: left out of the map: {', '.join(left)} ({len(counts[HELD[0]]['keyframes'])} keyframes)", "",
          "Held-out runs of the standard path:", "",
          "| Setting | Gate | Runs | " + " | ".join(short(q) for q in HELD + [POOL]) + " |", "|---|---|---|" + "---|" * (len(HELD) + 1),
          "| | frames: known / new | | " + " | ".join(f"{n(q, 1)} / {n(q, 0)}" for q in HELD) + f" | {sum(n(q, 1) for q in HELD)} / {sum(n(q, 0) for q in HELD)} |"]
    for s in SETTINGS:
        for row, r in R[s].items():
            L.append(f"| {s} | {NAME[row]} | {len(r[POOL])} | " + " | ".join(cell(r[q]) for q in HELD + [POOL]) + " |")
    L += ["", "Extended path (known = on route + off route; new = rooms left out + rooms only the extended path enters). Last columns, pooled runs: share of the "
          "frames of each kind on which the gate fires at the oracle threshold, and the AUROC of new against the off-route known frames only.", "",
          "| Setting | Gate | " + " | ".join(short(q) for q in EXT + [XPOOL]) + " | Fires: on route / off route / new left out / new other rooms | AUROC, new against off route only |",
          "|---|---|" + "---|" * (len(EXT) + 3),
          "| | frames: known on route / off route / new | " + " | ".join(
              f"{int((counts[q]['stratum'] == 'on_route').sum())} / {int((counts[q]['stratum'] == 'off_route').sum())} / {n(q, 0)}" for q in EXT) + " | | | |"]
    for s in SETTINGS:
        for row, r in R[s].items():
            f = {k: np.mean([x["fires"][k] for x in r[XPOOL]]) for k in ("on_route", "off_route", "new_left", "new_other")}
            L.append(f"| {s} | {NAME[row]} | " + " | ".join(cell(r[q]) for q in EXT + [XPOOL]) +
                     f" | {f['on_route']:.2f} / {f['off_route']:.2f} / {f['new_left']:.2f} / {f['new_other']:.2f} | "
                     + cell(r[XPOOL], "auroc_off_route", "interval95_off_route", fw=False) + " |")
    L += ["", "Recall@1 within 2 keyframes on the known frames with a keyframe at their pose (mean over seeds):", "",
          "| Setting | Gate | " + " | ".join(short(q) for q in HELD + EXT) + " |", "|---|---|" + "---|" * len(HELD + EXT)]
    for s in SETTINGS:
        for row, r in R[s].items():
            if row != "akida_keyframes":
                L.append(f"| {s} | {NAME[row].split(',')[0]} | " + " | ".join(f"{mean_of(r[q], 'recall1_within_2'):.2f}" for q in HELD + EXT) + " |")
    L += ["", "Setting all_notmap, the rule with no threshold (fire when the output 'not in the map' is the largest on the 5-frame mean): detected / false wakes", "",
          "| Gate | " + " | ".join(short(q) for q in COLS) + " |", "|---|" + "---|" * len(COLS)]
    for row in ("akida_margin", "sad_margin", "hog_margin"):
        if row in R["all_notmap"]:
            r = R["all_notmap"][row]
            L.append(f"| {NAME[row]} | " + " | ".join(
                f"{np.mean([x['class_rule']['detected'] for x in r[q]]):.2f} / {np.mean([x['class_rule']['false_wake_rate'] for x in r[q]]):.2f}" for q in COLS) + " |")
    # ----- non-overlap verdict: the network against SAD and HOG with the same images -----
    pairs = [("1", "akida", "sad", "hog"), ("all", "akida", "sad", "hog"), ("all_notmap", "akida_margin", "sad_margin", "hog_margin"),
             ("all_notmap", "akida_keyframes", "sad_margin", "hog_margin")]
    L += ["", "Akida gate against SAD and HOG with the same images, separate intervals (above / BELOW / no):", ""]
    verdict[split] = {}
    for s, ak, sad, hog in pairs:
        if ak not in R[s]:
            continue
        v = verdict[split][f"{s}/{ak}"] = {}
        for q in COLS:
            v[q] = {}
            for b in (sad, hog):
                (alo, ahi), (blo, bhi) = env(R[s][ak][q]), env(R[s][b][q])
                v[q][b] = "above" if alo > bhi else "BELOW" if ahi < blo else "no"
        L.append(f"- {s}, {NAME[ak]}: " + "; ".join(f"{short(q)}: SAD {v[q][sad]}, HOG {v[q][hog]}" for q in COLS))
    # the best HOG row of the split, whatever its setting, against every network row
    best = {q: max(((s, r) for s in SETTINGS for r in R[s] if r.startswith("hog")), key=lambda k: mean_of(R[k[0]][k[1]][q], "auroc")) for q in (POOL, XPOOL)}
    summary[split] = {}
    for q in (POOL, XPOOL):
        bs, br = best[q]
        blo, bhi = env(R[bs][br][q])
        summary[split][q] = {"best_hog": f"{bs}/{br}", "best_hog_auroc": mean_of(R[bs][br][q], "auroc"), "akida": {}}
        for s in SETTINGS:
            for r in R[s]:
                if r.startswith("akida"):
                    alo, ahi = env(R[s][r][q])
                    summary[split][q]["akida"][f"{s}/{r}"] = {"auroc": mean_of(R[s][r][q], "auroc"),
                                                             "verdict": "above" if alo > bhi else "BELOW" if ahi < blo else "no"}
        L.append(f"- {q}: best HOG row is {bs}, {NAME[br]} ({summary[split][q]['best_hog_auroc']:.2f}). Network rows against it: " + "; ".join(
            f"{k.split('/')[0]}, {NAME[k.split('/')[1]]} {v['auroc']:.2f} {v['verdict']}" for k, v in summary[split][q]["akida"].items()))
    L.append("")

if chip:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L += ["## The trained models", "",
          "Fit on the AKD1000 device model (MapMode.Minimal); agreement of the Akida model with the 4-bit Keras model on the frames of one held-out run;",
          "accuracy of the Akida model on its own training images as seen at inference (keyframe within 2; for the class 'not in the map': named as such).", "",
          "| Split | Setting | Seed | Images | Steps float + QAT | Processors of 78 | Akida vs Keras: correlation / top-1 | Own keyframes within 2 | "
          "All training images within 2 | 'Not in the map' images named so / keyframe images named so | Loss float first -> last | Loss QAT first -> last | Minutes |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    col = {"1": "tab:blue", "all": "tab:green", "all_notmap": "tab:red"}
    for key, r in chip.items():
        split, s, k = key.split("/")
        o = r["own_training_images"] or {}
        fit = r["fit_minimal"]
        nm = "-" if o.get("notmap_named_notmap") is None else f"{o['notmap_named_notmap']:.2f} / {o['keyframe_images_named_notmap']:.2f}"
        L.append(f"| {split} | {s} | {k} | {r['training_images']} | {r['steps_float']} + {r['steps_qat']} | "
                 f"{fit.get('processors', 'DOES NOT MAP')} | {r['akida_vs_keras_correlation']:.4f} / {r['akida_vs_keras_top1']:.3f} | "
                 f"{r['own_keyframes_within_2']:.2f} | {o.get('keyframe_top1_within_2', float('nan')):.2f} | {nm} | "
                 f"{r['loss_float'][0]:.2f} -> {r['loss_float'][-1]:.2f} | {r['loss_qat'][0]:.2f} -> {r['loss_qat'][-1]:.2f} | {r['train_seconds'] / 60:.0f} |")
        for j, kind in enumerate(("loss_float", "loss_qat")):
            ax[j].plot(np.arange(1, 11), r[kind], color=col[s], ls="-" if split == "A" else "--", lw=1,
                       label=f"{s}, split {split}" if k == str(a.seeds[0]) else None)
    for j, t in enumerate(("float training", "quantization-aware training")):
        ax[j].set_title(f"loss per epoch (a tenth of the steps), {t}"); ax[j].set_xlabel("epoch"); ax[j].set_yscale("log"); ax[j].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/loss_curves.png", dpi=80); plt.close(fig)
    L += ["", "Loss per epoch of every model: loss_curves.png and results.json (key chip)."]
if fit_fail:
    L += ["", "MODELS THAT DO NOT MAP ON THE AKD1000 DEVICE MODEL: " + "; ".join(fit_fail)]
if not_run:
    L += ["", "Not run (model file missing): " + "; ".join(not_run) + "."]
L += ["", "Not run here: the pretrained gate, the VPRTempo-style gate, SALAD, the calibrated threshold, energy, the board."]
open(f"{out}/results.md", "w").write("\n".join(L) + "\n")
json.dump({"settings": c2, "results": res, "verdict": verdict, "against_best_hog": summary, "chip": chip, "not_run": not_run},
          open(f"{out}/results.json", "w"), indent=1)
print("\n".join(L))
