"""Time per frame against the number of stored keyframes. CPU only, nothing is trained.

  SAD and HOG   one query frame against N stored keyframes: resize, descriptor, match (other_gates.py, unchanged code)
  Akida gate    one forward pass of the gate with its output layer sized for N keyframes: the network of gate.py with
                untrained weights, quantized to 4 bits, converted, run on the Akida SOFTWARE backend (a CPU
                simulation, not the chip). Also: does that model map on the AKD1000 device model?

Random images. Each frame is timed alone, as the gate would get it from a camera. Run it on an idle machine.
Usage: python scaling_timing.py [--sizes 100 1000 10000] [--frames 100]
Writes runs/v3/scaling/timing.md, timing.json and timing.png.
"""
import argparse, json, os, platform, time
import numpy as np
from PIL import Image
import gatelib as gl
import other_gates as og

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 10000])
ap.add_argument("--frames", type=int, default=100)
ap.add_argument("--out", default=os.path.join(gl.HERE, "runs/v3/scaling"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)
image = lambda: Image.fromarray(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8))     # the size frames are stored at
queries = [image() for _ in range(a.frames)]


def per_frame(fn, items):
    fn(items[0])                                         # one call first, not timed
    t = []
    for it in items:
        t0 = time.perf_counter()
        fn(it)
        t.append(1e3 * (time.perf_counter() - t0))
    return {"median_ms": float(np.median(t)), "mean_ms": float(np.mean(t)), "p95_ms": float(np.percentile(t, 95))}


rows = []
for n in a.sizes:
    refs = [Image.fromarray(rng.integers(0, 256, (32, 64, 3), dtype=np.uint8)) for _ in range(n)]
    row = {"keyframes": n}
    for cls in (og.Sad, og.Hog):
        gate = cls().fit(refs)
        row[cls.key] = per_frame(lambda im: gate.score([im]), queries)
    rows.append(row)
    print(n, {k: round(v["median_ms"], 3) for k, v in row.items() if isinstance(v, dict)}, flush=True)

import tensorflow as tf
import tf_keras as keras
from quantizeml.models import quantize, QuantizationParams
from cnn2snn import convert, set_akida_version, AkidaVersion
d = gl.draft_recipe()
x = np.stack([gl.to_input(im, d.W, d.H) for im in queries])
for row in rows:
    n = row["keyframes"]
    keras.utils.set_random_seed(0)
    model = d.build(n)                                   # untrained weights: only the size of the output layer changes
    qp = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4, per_tensor_activations=True)
    qmodel = quantize(model, qparams=qp, samples=x, num_samples=len(x), batch_size=50, epochs=1)
    with set_akida_version(AkidaVersion.v1):
        ak = convert(qmodel)
    row["akida_software"] = per_frame(lambda im: ak.predict(im[None]), list(x))
    row["akida_parameters"] = int(model.count_params())
    try:
        row["akida_fit_akd1000"] = gl.processors(ak, "Minimal")
    except Exception as e:
        row["akida_fit_akd1000"] = {"error": str(e)}
    print(n, "akida", round(row["akida_software"]["median_ms"], 3), row["akida_fit_akd1000"], flush=True)

cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor()) \
    if os.path.exists("/proc/cpuinfo") else platform.processor()
rep = {"cpu": cpu, "cores": os.cpu_count(), "frames_timed": a.frames, "rows": rows,
       "what": "time of one frame alone; SAD and HOG: resize to 64x32, descriptor and match against N keyframes; "
               "Akida gate: one predict() on the software backend (CPU), output layer of N neurons, untrained weights"}
json.dump(rep, open(f"{a.out}/timing.json", "w"), indent=1)
fit = lambda r: (f"{r['akida_fit_akd1000']['processors']} of {r['akida_fit_akd1000']['of']} processors"
                 if "processors" in r["akida_fit_akd1000"] else "DOES NOT MAP: " + r["akida_fit_akd1000"]["error"][:80])
L = [f"Time per frame against the number of stored keyframes. CPU: {cpu}, {os.cpu_count()} cores. Random images, {a.frames} frames timed one at a time.",
     "SAD and HOG: resize, descriptor and match against all keyframes. Akida gate: one forward pass on the SOFTWARE backend",
     "(a CPU simulation, not the chip), output layer of N neurons, untrained weights. Not a measurement of the board.",
     "The software backend's time can depend on how many neurons are active; trained gates took 2.1 to 2.8 ms per frame in the dry runs.", "",
     "| Stored keyframes | SAD, ms per frame (median / p95) | HOG, ms per frame (median / p95) | Akida gate on the software backend, ms per frame (median / p95) | Gate parameters | Gate on the AKD1000 device model (MapMode.Minimal) |",
     "|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['keyframes']} | {r['sad']['median_ms']:.2f} / {r['sad']['p95_ms']:.2f} | {r['lowres_hog']['median_ms']:.2f} / {r['lowres_hog']['p95_ms']:.2f} | "
             f"{r['akida_software']['median_ms']:.2f} / {r['akida_software']['p95_ms']:.2f} | {r['akida_parameters']} | {fit(r)} |")
open(f"{a.out}/timing.md", "w").write("\n".join(L) + "\n")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ns = [r["keyframes"] for r in rows]
for key, name, mk in (("sad", "SAD", "o"), ("lowres_hog", "HOG", "s"), ("akida_software", "Akida gate, software backend", "^")):
    ax.plot(ns, [r[key]["median_ms"] for r in rows], marker=mk, label=name)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("stored keyframes"); ax.set_ylabel("ms per frame on the CPU (median)")
ax.set_title("Time per frame against the number of keyframes")
ax.grid(True, which="both", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(f"{a.out}/timing.png", dpi=120)
print("\n".join(L))
