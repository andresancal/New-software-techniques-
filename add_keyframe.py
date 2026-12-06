"""Add one keyframe to the edge-learning gate from a single image. No retraining.

Usage:
  python add_keyframe.py --model runs/kitti_06_pretrained_holdout/gate_edge.fbz \
                         --image data/kitti/sequences/06/image_0/000545.png \
                         --out runs/kitti_06_pretrained_holdout/gate_edge_plus1.fbz

The model must come from gate_pretrained.py (its last layer is compiled for Akida
learning). The script adds one neuron with Model.add_classes(1), then learns the
new keyframe with one Model.fit() call on that single image.

With the AKD1000 connected, the model is mapped to the board before fit(), so the
learning step runs on the chip. Without it, the same calls run on the software
backend. The on-chip path has not been tested: see the README checklist.
"""
import argparse
import numpy as np
from PIL import Image
import akida
import gatelib as gl

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--backend", default="auto", choices=["auto", "software", "board"])
a = ap.parse_args()

import os
if not os.path.exists(a.model) or not os.path.exists(a.image):
    raise SystemExit(f"error: file not found: {a.model if not os.path.exists(a.model) else a.image}")
model = akida.Model(a.model)
if model.learning is None:
    raise SystemExit("this model has no learning layer: build it with gate_pretrained.py")
h, w, _ = model.input_shape
x = gl.to_input(Image.open(a.image), w, h)[None]
new = model.output_shape[-1]

before = model.predict(x).reshape(-1)
model.add_classes(1)                      # one more neuron in the last layer, earlier keyframes are kept
devices = akida.devices() if a.backend != "software" else []
if a.backend == "board" and not devices:
    raise SystemExit("error: backend 'board' requested but akida.devices() found no device. Run: python check_board.py")
if devices:
    mode = gl.load_config()["board"]["map_mode"]          # the same mapping mode as hil_run.py
    try:
        model.map(devices[0], mode=getattr(akida.MapMode, mode))
    except Exception as e:
        raise SystemExit(f"error: the model could not be mapped to the device with MapMode.{mode}: {e}")
    print("learning on the board:", devices[0].version)
else:
    print("learning on the software backend (no Akida device found)")
try:
    model.fit(x, new)                     # one image, one call
except Exception as e:
    raise SystemExit(f"error: the learning step failed on the {'board' if devices else 'software backend'}: {e}")
after = model.predict(x).reshape(-1)
model.save(a.out)

print(f"keyframes: {new} -> {model.output_shape[-1]} (new keyframe index {new})")
print(f"largest output for this image before: {before.max():.0f} (keyframe {before.argmax()})")
print(f"largest output for this image after:  {after.max():.0f} (keyframe {after.argmax()})")
print("the image now selects the new keyframe:", bool(after.argmax() == new))
print("saved:", a.out)
