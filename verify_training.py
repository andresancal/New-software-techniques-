"""Training sanity of the KITTI gates, from re-runs of train_gate.py.

First re-run every reported model into runs/verify (about 5 minutes each on a laptop CPU):
  for s in 00 05 06; do for k in 0 1 2; do
    python train_gate.py --dataset kitti --seq $s --seed $k --out runs/verify/kitti_$s/seed$k; done; done
Then: python verify_training.py

A re-run counts for a reported model only if its gate.fbz is byte-identical to runs/v2/kitti_<seq>/seed<k>/gate.fbz.
Writes runs/verify/training_checks.md and .json and runs/verify/training_loss.png.
"""
import glob, hashlib, json, os
import numpy as np
import gatelib as gl

OUT = os.path.join(gl.HERE, "runs/verify")
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
runs, flags = [], []
for rep in sorted(glob.glob(f"{OUT}/kitti_*/seed*/train_report.json")):
    seq, seed = rep.split("kitti_")[1][:2], int(rep.split("seed")[1].split("/")[0])
    r = json.load(open(rep))
    t = r["training"]
    ref = f"{gl.HERE}/runs/v2/kitti_{seq}/seed{seed}/gate.fbz"
    lf, lq = t["loss_per_epoch_float"], t["loss_per_epoch_qat"]
    row = {"seq": seq, "seed": seed, "sha256": sha(os.path.dirname(rep) + "/gate.fbz")[:12],
           "same_as_reported_model": os.path.exists(ref) and sha(ref) == sha(os.path.dirname(rep) + "/gate.fbz"),
           "loss_float": lf, "loss_qat": lq, "finite": t["loss_finite"],
           "float_down": lf[-1] < lf[0], "float_monotone_after_epoch_1": bool(np.all(np.diff(lf) < 0.02 * lf[0])),
           "qat_first_over_float_last": lq[0] / lf[-1], "qat_last_over_float_last": lq[-1] / lf[-1],
           "own": t["own_keyframes"], "correlation": r["akida_vs_keras_output_correlation"],
           "top1_agreement": r["akida_vs_keras_top1_agreement"],
           "per_tensor": all(v == "per-tensor" for v in t["activation_quantizer_axis"].values()) and bool(t["activation_quantizer_axis"]),
           "layers": t["layer_activity_on_query"], "auroc_draft": r["akida"]["auroc"],
           "auroc_keras_minus_akida": r["keras_4bit"]["auroc"] - r["akida"]["auroc"],
           "false_wake_keras_minus_akida": r["keras_4bit"]["false_wake_rate_at_90"] - r["akida"]["false_wake_rate_at_90"]}
    runs.append(row)
    name = f"KITTI {seq} seed {seed}"
    if not row["finite"]:
        flags.append(f"{name}: loss is not finite")
    if not row["float_down"]:
        flags.append(f"{name}: float loss did not go down")
    if row["qat_first_over_float_last"] > 1.5:
        flags.append(f"{name}: loss jumped by x{row['qat_first_over_float_last']:.2f} when quantization started")
    if lq[-1] > lq[0]:
        flags.append(f"{name}: loss did not go down during the quantization-aware stage ({lq[0]:.3f} to {lq[-1]:.3f})")
    if row["own"]["akida"]["top1_within_2"] < 0.9:
        flags.append(f"{name}: the Akida model recognises only {row['own']['akida']['top1_within_2']:.0%} of its own keyframes (within 2)")
    if row["correlation"] < 0.99 or not row["per_tensor"]:
        flags.append(f"{name}: Akida and Keras disagree (correlation {row['correlation']:.3f}) or per_tensor_activations is off")
    if not row["same_as_reported_model"]:
        flags.append(f"{name}: the re-run is not byte-identical to the reported model")
    for layer, v in row["layers"].items():
        if v["zero"] > 0.95 or v["at_max"] > 0.2 or v["channels_always_zero"] > v["channels"] // 2:
            flags.append(f"{name}: layer {layer} zero {v['zero']:.2f}, at max {v['at_max']:.2f}, "
                         f"{v['channels_always_zero']} of {v['channels']} channels never active")

f2 = lambda v: f"{v:.2f}"
L = ["Loss is the mean over one tenth of the training steps (300 steps float, 150 steps quantization-aware). The training batches are",
     "augmented, so the loss never reaches 0. \"Own keyframes\" are the un-augmented keyframe images as the gate sees them at inference:",
     "exact class / within 2 classes (the labels are soft over +-2 neighbours).", "",
     "| Seq | Seed | Same file as the reported model | Float loss, epoch 1 -> 10 | QAT loss, epoch 1 -> 10 | QAT epoch 1 / float epoch 10 |"
     " Own keyframes: float | Keras 4-bit | Akida | Akida vs Keras: correlation / top-1 | per_tensor |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    o = r["own"]
    L.append(f"| {r['seq']} | {r['seed']} | {'yes' if r['same_as_reported_model'] else 'NO'} | {r['loss_float'][0]:.3f} -> {r['loss_float'][-1]:.3f} | "
             f"{r['loss_qat'][0]:.3f} -> {r['loss_qat'][-1]:.3f} | {r['qat_first_over_float_last']:.2f} | "
             + " | ".join(f"{o[k]['top1_exact']:.2f} / {o[k]['top1_within_2']:.2f}" for k in ("float", "keras_4bit", "akida"))
             + f" | {r['correlation']:.4f} / {r['top1_agreement']:.3f} | {'yes' if r['per_tensor'] else 'NO'} |")
L += ["", "Layer activity of the Akida model on the query frames: share of activations that are zero / share at the largest value (15) /",
      "channels that are never active.", "", "| Seq | Seed | conv_0 | sep_1 | sep_2 | sep_3 |", "|---|---|---|---|---|---|"]
for r in runs:
    L.append(f"| {r['seq']} | {r['seed']} | " + " | ".join(
        f"{v['zero']:.2f} / {v['at_max']:.3f} / {v['channels_always_zero']} of {v['channels']}" for v in r["layers"].values()) + " |")
by = {}
for r in runs:
    by.setdefault(r["seq"], []).append(r)
L += ["", "Seeds: " + "; ".join(f"KITTI {s}: {len({r['sha256'] for r in v})} different models from {len(v)} seeds, draft AUROC "
                                + ", ".join(f2(r['auroc_draft']) for r in v) for s, v in by.items()),
      "", "Keras 4-bit against Akida at the level of the gate (draft framing, 5-frame mean): largest AUROC difference "
      f"{max(abs(r['auroc_keras_minus_akida']) for r in runs):.3f}, largest false-wake difference "
      f"{max(abs(r['false_wake_keras_minus_akida']) for r in runs):.3f} over {len(runs)} runs.",
      "", "Flags: " + ("none" if not flags else "")] + [f"- {f}" for f in flags]
open(f"{OUT}/training_checks.md", "w").write("\n".join(L) + "\n")
json.dump({"runs": runs, "flags": flags}, open(f"{OUT}/training_checks.json", "w"), indent=1)
print("\n".join(L))

# ---------- the pretrained gate cannot be seeded: spread over repeats ----------
import evalproto as ev
cfg = gl.load_config()
k5, fr = cfg["gate"]["smooth_frames"], cfg["framing"]
rep = {}
for f in sorted(glob.glob(f"{gl.HERE}/runs/v2/kitti_*/scores/akida_pretrained_*.json")):
    seq, size = f.split("kitti_")[1][:2], f.split("pretrained_")[1].split(".")[0]
    rep.setdefault((seq, size), []).append(("reported", f))
for f in sorted(glob.glob(f"{OUT}/pretrained_repeats/*/scores_akida_pretrained.json")):
    seq, size, r = os.path.basename(os.path.dirname(f)).split("_")
    rep.setdefault((seq, size), []).append((r, f))
P = ["", "Pretrained gate (AkidaNet edge + on-chip learning layer). Its learning step has no seed in akida 2.19.3, so two runs of",
     "the same command give different models. Each cell: reported run, then the repeats. Mapped framing.", "",
     "| Seq | Input | Runs | AUROC | False wakes at 90% detected (oracle) | Calibrated: detected / false wakes | Same model file every run |",
     "|---|---|---|---|---|---|---|"]
pre = []
for (seq, size), files in sorted(rep.items()):
    ms = []
    for name, f in files:
        d = json.load(open(f))
        m = ev.evaluate_mapped(d["scores"], d["revisit"], k5, fr["detected"], fr["calibration_part"])
        ms.append({"run": name, "auroc": m["auroc"], "false_wake_rate": m["oracle"]["false_wake_rate"],
                   "calibrated_detected": m["calibrated"]["test"]["detected"], "calibrated_false_wake": m["calibrated"]["test"]["false_wake_rate"],
                   "scores_sha": hashlib.sha256(json.dumps(d["scores"]).encode()).hexdigest()[:10]})
    pre.append({"seq": seq, "size": size, "runs": ms})
    c = lambda key: ", ".join(f"{x[key]:.2f}" for x in ms)
    P.append(f"| {seq} | {size}x{size} | {len(ms)} | {c('auroc')} | {c('false_wake_rate')} | "
             + ", ".join(f"{x['calibrated_detected']:.2f} / {x['calibrated_false_wake']:.2f}" for x in ms)
             + f" | {'yes' if len({x['scores_sha'] for x in ms}) == 1 else 'NO'} |")
open(f"{OUT}/training_checks.md", "a").write("\n".join(P) + "\n")
json.dump({"runs": runs, "flags": flags, "pretrained_repeats": pre}, open(f"{OUT}/training_checks.json", "w"), indent=1)
print("\n".join(P))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(by), figsize=(4.2 * len(by), 3.2), sharey=True, squeeze=False)
    for a, (s, v) in zip(ax[0], by.items()):
        for r in v:
            a.plot(range(1, 21), r["loss_float"] + r["loss_qat"], color="black", lw=1, ls=["-", "--", ":"][r["seed"] % 3], label=f"seed {r['seed']}")
        a.axvline(10.5, color="black", lw=0.5)
        a.set_title(f"KITTI {s}", fontsize=10)
        a.set_xlabel("epoch (1-10 float, 11-20 quantization-aware)", fontsize=8)
        a.legend(fontsize=8, frameon=False)
    ax[0][0].set_ylabel("training loss")
    fig.tight_layout()
    fig.savefig(f"{OUT}/training_loss.png", dpi=130)
    print("plot:", f"{OUT}/training_loss.png")
except ImportError:
    print("matplotlib is not installed: no plot, the losses are in training_checks.json")
