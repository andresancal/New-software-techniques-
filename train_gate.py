"""Train, quantize and convert the gate for one protocol, with the recipe of gate.py.

Usage:
  python train_gate.py --dataset kitti --seq 06 --out runs/kitti_06
  python train_gate.py --dataset gardens --fold A --query day_right --out runs/gardens_A_new

The network, augmentation, soft labels, quantization and conversion are the
functions of gate.py, loaded as they are (see gatelib.draft_recipe). Only the
data source changes: one output per stored keyframe, one image per keyframe.
To reproduce the draft's GardensPoint numbers use gate.py itself (README, step 3).

Writes to --out:
  gate.fbz             converted Akida model
  train_report.json    metrics of the float, Keras 4-bit and Akida models, their agreement, and the
                       training sanity block (loss per epoch, own-keyframe accuracy, layer activity)
  scores_akida.json    per-frame scores of the Akida model on the software backend
"""
import argparse, json, os, time
import numpy as np
import gatelib as gl
import evalproto as ev

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="kitti", choices=["kitti", "gardens", "stlucia", "stlucia_mv", "cold", "cold2"])
ap.add_argument("--views", default="1", help="cold: training runs per keyframe, a key of cold.train_sessions in config.yaml; "
                                             "cold2: the setting, 1, all or all_notmap (--fold is the split of the rooms)")
ap.add_argument("--scale-steps", action="store_true",
                help="multiply the training steps by (training images / keyframes), so that every image is seen about "
                     "as often as with one image per keyframe")
ap.add_argument("--seq", default="06")
ap.add_argument("--fold", default="A")
ap.add_argument("--query", default=None, help="gardens: day_right (default) or night_right; stlucia: a traverse name")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps-float", type=int, default=None)
ap.add_argument("--steps-qat", type=int, default=None)
a = ap.parse_args()

cfg = gl.load_config()
d = gl.draft_recipe()
import akida
import tensorflow as tf
import tf_keras as keras
from cnn2snn import convert, set_akida_version, AkidaVersion
from quantizeml.models import quantize, QuantizationParams

os.makedirs(a.out, exist_ok=True)
proto = gl.get_protocol(cfg, a.dataset, fold=a.fold, query=a.query, seq=a.seq, views=a.views)
n_kf = len(proto["keyframes"])
n_out = n_kf + proto.get("extra_classes", 0)        # cold2, setting all_notmap: one more output, "not in the map"
scale = len(proto.get("train_images", proto["keyframes"])) / n_kf if a.scale_steps else 1.0
steps_float = int(round((a.steps_float or d.STEPS_FLOAT) * scale / 10)) * 10
steps_qat = int(round((a.steps_qat or d.STEPS_QAT) * scale / 10)) * 10
g = cfg["gate"]
print(f"{proto['name']}: {n_kf} keyframes, {len(proto['queries'])} query frames, "
      f"{int((proto['revisit'] == 1).sum())} known, {int((proto['revisit'] == 0).sum())} new", flush=True)

# one image per keyframe, or several views of each keyframe (same network, same labels, same augmentation)
x_tr = gl.load_inputs(proto.get("train_images", proto["keyframes"]), d.BIG_W, d.BIG_H)
y_all = np.eye(n_out, dtype=np.float32)              # the extra class, if any, has a plain one-hot target
y_all[:n_kf, :n_kf] = d.soft_labels(n_kf)
y_tr = y_all[proto["train_labels"]] if "train_labels" in proto else y_all
if "train_images" in proto:
    print(f"training images: {len(x_tr)} from {proto['views_found']}; steps {steps_float} float, {steps_qat} QAT", flush=True)
q = gl.load_inputs(proto["queries"], d.W, d.H)

tf.keras.utils.set_random_seed(a.seed); keras.utils.set_random_seed(a.seed)
t0 = time.time()
model = d.build(n_out)
d.fit(model, x_tr, y_tr, steps_float, 3e-3)
loss_float = [float(v) for v in model.history.history["loss"]]
# Akida 1.0 needs one activation scale per layer. Without per_tensor_activations=True
# the converted model silently disagrees with the Keras model.
qp = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4, per_tensor_activations=True)
qmodel = quantize(model, qparams=qp, samples=d.center(x_tr), num_samples=len(x_tr), batch_size=50, epochs=1)
d.fit(qmodel, x_tr, y_tr, steps_qat, 3e-4)
loss_qat = [float(v) for v in qmodel.history.history["loss"]]
with set_akida_version(AkidaVersion.v1):
    ak = convert(qmodel)
seconds = time.time() - t0


def score(out):
    out = out[:, :n_kf]                               # the keyframe outputs
    return ev.evaluate(out.max(1), proto["revisit"], out.argmax(1), proto["truth"], k=g["smooth_frames"],
                       caught=g["revisits_caught"], tolerance=g["recall_tolerance"])


f = model.predict(q, verbose=0)
k4 = qmodel.predict(q, verbose=0)
pot = ak.predict(q).reshape(len(q), -1)
corr = float(np.corrcoef(k4.ravel(), pot.ravel())[0, 1])
report = {"protocol": proto["name"], "backend": "software", "seed": a.seed, "keyframes": n_kf, "params": int(model.count_params()),
          "training_images": int(len(x_tr)), "views_per_run": proto.get("views_found"), "outputs": n_out,
          "steps_float": steps_float, "steps_qat": steps_qat, "train_seconds": seconds,
          "float": score(f), "keras_4bit": score(k4), "akida": score(pot),
          "akida_vs_keras_output_correlation": corr,
          "akida_vs_keras_top1_agreement": float((pot.argmax(1) == k4.argmax(1)).mean())}

# ---------- training sanity (reporting only, after training, so it cannot change the result) ----------
x_kf = gl.load_inputs(proto["keyframes"], d.W, d.H)       # the keyframes as the gate sees them at inference
own = np.arange(n_kf)


def own_keyframe(out):
    err = np.abs(out.argmax(1) - own)
    return {"top1_exact": float((err == 0).mean()), "top1_within_2": float((err <= 2).mean())}


layers = {}
for i, layer in enumerate(ak.layers[:-1]):                # activations after each layer, on the query frames
    o = akida.Model(layers=ak.layers[:i + 1]).forward(q)
    top = 2 ** layer.parameters.act_bits - 1
    layers[layer.name] = {"zero": float((o == 0).mean()), "at_max": float((o == top).mean()), "max_value": top,
                          "channels_always_zero": int((o.reshape(-1, o.shape[-1]).max(0) == 0).sum()),
                          "channels": int(o.shape[-1])}
axes = {l.name: l.out_quantizer.get_config().get("axis") for l in qmodel.layers if getattr(l, "out_quantizer", None)}
report["training"] = {
    "loss_per_epoch_float": loss_float, "loss_per_epoch_qat": loss_qat,
    "steps_per_epoch": {"float": steps_float // 10, "qat": steps_qat // 10},
    "loss_finite": bool(np.isfinite(loss_float + loss_qat).all()),
    "loss_went_down": {"float": loss_float[-1] < loss_float[0], "qat": loss_qat[-1] <= loss_qat[0]},
    "qat_first_epoch_over_float_last_epoch": loss_qat[0] / loss_float[-1],
    "own_keyframes": {"float": own_keyframe(model.predict(x_kf, verbose=0)),
                      "keras_4bit": own_keyframe(qmodel.predict(x_kf, verbose=0)),
                      "akida": own_keyframe(ak.predict(x_kf).reshape(n_kf, -1))},
    "layer_activity_on_query": layers,
    "activation_quantizer_axis": axes,
    "input": {"dtype": str(q.dtype), "shape": list(q.shape[1:]), "min": int(q.min()), "max": int(q.max())}}

if "train_labels" in proto:                      # every training image as the gate sees it at inference (Akida model)
    lab = np.asarray(proto["train_labels"])
    top = ak.predict(gl.load_inputs(proto["train_images"], d.W, d.H)).reshape(len(lab), -1).argmax(1)
    kf_img = lab < n_kf
    report["training"]["own_training_images"] = {
        "keyframe_images": int(kf_img.sum()), "keyframe_top1_within_2": float((np.abs(top - lab)[kf_img] <= 2).mean()),
        "notmap_images": int((~kf_img).sum()),
        "notmap_named_notmap": float((top[~kf_img] == n_kf).mean()) if (~kf_img).any() else None,
        "keyframe_images_named_notmap": float((top[kf_img] == n_kf).mean()) if n_out > n_kf else None}

ak.save(f"{a.out}/gate.fbz")
ak.forward(q)                                   # statistics must be read before any mapping
report["activity"] = str(ak.statistics)
try:
    report["fit_minimal"] = gl.processors(f"{a.out}/gate.fbz", "Minimal")
except RuntimeError as e:                       # the model converts but the AKD1000 device model refuses to map it
    report["fit_minimal"] = {"error": str(e)}
ev.save_scores(f"{a.out}/scores_akida.json", "akida gate (software backend)", proto, pot[:, :n_kf].max(1), pot[:, :n_kf].argmax(1))
json.dump(report, open(f"{a.out}/train_report.json", "w"), indent=1)

print(ev.table([("float", report["float"]), ("Keras 4-bit", report["keras_4bit"]), ("Akida", report["akida"])]))
print(f"Akida against Keras 4-bit: output correlation {corr:.4f}, top-1 agreement "
      f"{report['akida_vs_keras_top1_agreement']:.3f}")
print("processors (Minimal):", report["fit_minimal"])
if corr < 0.99:
    raise SystemExit("WARNING: the converted model does not match the Keras model (correlation below 0.99). "
                     "Check per_tensor_activations.")
