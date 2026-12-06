"""Second configuration: frozen pretrained backbone and an on-chip learning last layer.

Usage:
  python gate_pretrained.py --dataset kitti --seq 06 --out runs/kitti_06_pretrained
  python gate_pretrained.py --dataset gardens --fold A --query day_right --out runs/gardens_A_pretrained
  python gate_pretrained.py --dataset kitti --seq 06 --hold-out 1 --out runs/kitti_06_pretrained_holdout

Backbone: BrainChip's AkidaNet at half width, pretrained on ImageNet and quantized for
Akida 1.0, with the edge "spike generator" layer that gives 2048 binary outputs.
  --size 224  akida_models.akidanet_edge_imagenet_pretrained() (file hash checked by the package)
  --size 160  akidanet_imagenet_160_alpha_50_edge_iq8_wq4_aq4.h5 from data.brainchip.com. The installed
              akida_models has no helper for it, so it is fetched by URL and its hash is not checked. The classifier is removed
and replaced with an Akida FullyConnected layer with one neuron per keyframe, trained
with Akida's built-in learning rule from ONE image per keyframe. No gradient training.

--hold-out n leaves the last n keyframes out, so add_keyframe.py can add them later.

Checked on akida 2.19.3 (software backend):
  - the learning layer must receive binary inputs and have binary weights
  - num_weights cannot exceed the number of inputs (2048)
  - learning after mapping needs the physical board

Writes to --out: gate_edge.fbz, train_report.json, scores_akida_pretrained.json
"""
import argparse, json, os, time
import numpy as np
import gatelib as gl
import evalproto as ev

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="kitti", choices=["kitti", "gardens", "stlucia"])
ap.add_argument("--seq", default="06")
ap.add_argument("--fold", default="A")
ap.add_argument("--query", default=None, help="gardens: day_right (default) or night_right; stlucia: a traverse name")
ap.add_argument("--hold-out", type=int, default=0)
ap.add_argument("--size", type=int, default=None, choices=[160, 224])
ap.add_argument("--out", required=True)
a = ap.parse_args()

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import akida
from cnn2snn import convert, set_akida_version, AkidaVersion
from akida_models import akidanet_edge_imagenet_pretrained

cfg = gl.load_config()
p, g = cfg["pretrained"], cfg["gate"]
os.makedirs(a.out, exist_ok=True)
proto = gl.get_protocol(cfg, a.dataset, fold=a.fold, query=a.query, seq=a.seq)
n_all = len(proto["keyframes"])
n_kf = n_all - a.hold_out
size = a.size or p["input"]

t0 = time.time()
URL_160 = "https://data.brainchip.com/models/AkidaV1/akidanet_edge/akidanet_imagenet_160_alpha_50_edge_iq8_wq4_aq4.h5"
with set_akida_version(AkidaVersion.v1):                  # downloads from data.brainchip.com on first use
    if size == 224:
        keras_model = akidanet_edge_imagenet_pretrained()
    else:
        from akida_models.utils import fetch_file
        from akida_models.model_io import load_model
        keras_model = load_model(fetch_file(URL_160, fname=os.path.basename(URL_160), cache_subdir="models"))
    ak = convert(keras_model)
ak.pop_layer()                                            # drop the ImageNet classifier
x_kf = gl.load_inputs(proto["keyframes"], size, size)
q = gl.load_inputs(proto["queries"], size, size)

spikes = ak.forward(x_kf[:n_kf])
per_frame = np.count_nonzero(spikes.reshape(n_kf, -1), axis=1)
num_weights = int(p["weights_factor"] * per_frame.mean())
ak.add(akida.FullyConnected(name="keyframes", units=n_kf, activation=False))
ak.compile(akida.AkidaUnsupervised(num_weights=num_weights, num_classes=n_kf,
                                   learning_competition=p["learning_competition"]))
for i in range(n_kf):                                     # one view per keyframe
    ak.fit(x_kf[i:i + 1], i)
seconds = time.time() - t0

pot = ak.predict(q).reshape(len(q), -1)
revisit, truth = proto["revisit"].copy(), proto["truth"].copy()
if a.hold_out:                                            # frames that match a held-out keyframe are not scored
    revisit[truth >= n_kf] = -1
metrics = ev.evaluate(pot.max(1), revisit, pot.argmax(1), truth, k=g["smooth_frames"],
                      caught=g["revisits_caught"], tolerance=g["recall_tolerance"])
ak.save(f"{a.out}/gate_edge.fbz")
ak.forward(q[:50])
report = {"protocol": proto["name"], "backend": "software", "backbone": f"AkidaNet 0.5 edge, ImageNet, {size}x{size}",
          "input": [size, size], "keyframes_learned": n_kf, "keyframes_held_out": a.hold_out,
          "views_per_keyframe": 1, "augmentation": "none", "spikes_into_learning_layer_mean": float(per_frame.mean()),
          "num_weights": num_weights, "learn_seconds": seconds, "akida": metrics,
          "self_recall": float((ak.predict(x_kf[:n_kf]).reshape(n_kf, -1).argmax(1) == np.arange(n_kf)).mean()),
          "activity": str(ak.statistics),
          "fit_minimal": gl.processors(f"{a.out}/gate_edge.fbz", "Minimal")}
ev.save_scores(f"{a.out}/scores_akida_pretrained.json", "akida gate, pretrained backbone + on-chip learning (software backend)",
               {"name": proto["name"], "revisit": revisit, "truth": truth}, pot.max(1), pot.argmax(1))
json.dump(report, open(f"{a.out}/train_report.json", "w"), indent=1)

print(f"{proto['name']}: {n_kf} keyframes learned from one image each in {seconds:.0f} s "
      f"({per_frame.mean():.0f} spikes per frame into the learning layer, num_weights {num_weights})")
print(ev.table([("akida gate, pretrained backbone + on-chip learning", metrics)]))
print("each keyframe image recalls its own keyframe:", report["self_recall"])
print("processors (Minimal):", report["fit_minimal"])
