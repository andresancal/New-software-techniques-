"""Run the saved gate on the AKD1000 and read power and speed.

Usage: python on_chip.py <gate.fbz> <GardensPointWalking dir>
Needs the Akida board and its driver. Prints frames per second, energy per
frame and the board's floor power, then checks that the chip gives the same
top-1 answers as the software backend.
"""
import sys
import numpy as np
from PIL import Image
import akida

fbz, root = sys.argv[1], sys.argv[2]
H, W, N = 64, 96, 200
x = np.stack([np.asarray(Image.open(f"{root}/day_right/Image{i:03d}.jpg").convert("RGB")
                         .resize((W, H), Image.BILINEAR)) for i in range(N)])

soft = akida.Model(fbz)
ref = soft.predict(x).reshape(N, -1)

devices = akida.devices()
if not devices:
    sys.exit("No Akida device found.")
dev = devices[0]
print("device:", dev.version)
dev.soc.power_measurement_enabled = True

hw = akida.Model(fbz)
hw.map(dev)
hw.summary()
for _ in range(5):                      # repeat so the power meter has samples
    out = hw.predict(x).reshape(N, -1)
print(hw.statistics)                    # fps and mJ/frame
print("floor power (mW):", dev.soc.power_meter.floor)
print("top-1 agreement chip vs software:", (out.argmax(1) == ref.argmax(1)).mean())
