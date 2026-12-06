"""How much of the AKD1000 does a network need?

Usage: python fit_check.py out/gate_A.fbz
Maps the gate and BrainChip's AkidaNet backbones (random weights; the fit only
depends on the layer shapes) to the AKD1000 device model in Minimal mode and
prints the neural processors each one needs. The chip has 78.
The default mapping mode (AllNps) spreads a model over all processors for speed,
so its count does not tell how much room is left.
"""
import os, sys, io, contextlib
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import akida
from cnn2snn import convert, set_akida_version, AkidaVersion
from quantizeml.models import quantize, QuantizationParams
from akida_models import akidanet_imagenet


def nps(model):
    model.map(akida.AKD1000(), mode=akida.MapMode.Minimal)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model.summary()
    row = [l.split() for l in buf.getvalue().splitlines() if l.strip().startswith("[")][0]
    return int(row[-3]), int(row[-5])        # processors, passes


print("gate:", nps(akida.Model(sys.argv[1])))
qp = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4,
                        per_tensor_activations=True)
for alpha, size in ((0.25, 160), (0.5, 160), (0.5, 224), (1.0, 224)):
    with set_akida_version(AkidaVersion.v1):
        m = akidanet_imagenet(input_shape=(size, size, 3), alpha=alpha, classes=100)
    x = np.random.randint(0, 255, (8, size, size, 3), dtype=np.uint8)
    qm = quantize(m, qparams=qp, samples=x, num_samples=8, batch_size=8, epochs=1)
    with set_akida_version(AkidaVersion.v1):
        ak = convert(qm)
    print(f"AkidaNet width {alpha}, {size}x{size}, {m.count_params():,} parameters:", nps(ak))
