"""Wake-up gate for place recognition, Akida 1.0 (AKD1000) flow.

Train a small CNN on one traverse (places as classes), quantize to 4 bits,
convert to an Akida model, and test it as a gate on other traverses:
does it fire on frames from mapped places and stay quiet on new ones?

Usage: python gate.py <GardensPointWalking dir> <out dir>
Runs on the Akida software backend. On a machine with the AKD1000, run
on_chip.py with the saved .fbz to execute the same model on the device.
"""
import json, os, sys, time
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
import tf_keras as keras
import akida
from cnn2snn import convert, set_akida_version, AkidaVersion
from quantizeml.models import quantize, QuantizationParams
from akida_models.layer_blocks import conv_block, separable_conv_block, dense_block

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
H, W = 64, 96            # network input
BIG_H, BIG_W = 96, 144   # training images are cropped from this size
N = 200                  # frames per traverse
N_MAP = 100              # places in the map
STEPS_FLOAT = int(os.environ.get("S1", 3000))
STEPS_QAT = int(os.environ.get("S2", 1500))
SMOOTH = 5               # frames averaged by the host for the smoothed gate


def load(traverse, h, w, gray=False):
    out = []
    for i in range(N):
        im = Image.open(f"{ROOT}/{traverse}/Image{i:03d}.jpg")
        im = im.convert("L" if gray else "RGB").resize((w, h), Image.BILINEAR)
        out.append(np.asarray(im))
    return np.stack(out)


train_big = load("day_left", BIG_H, BIG_W)
queries = {t: load(t, H, W) for t in ("day_right", "night_right")}


# ---------- training data ----------
def augment(x):
    """Random crop (60-100% of the frame), brightness, gamma, noise."""
    x = tf.cast(x, tf.float32)
    b = tf.shape(x)[0]
    hh = tf.random.uniform([b], 0.6, 1.0)
    ww = hh * tf.random.uniform([b], 0.85, 1.0)
    y0 = tf.random.uniform([b]) * (1 - hh)
    x0 = tf.random.uniform([b]) * (1 - ww)
    x = tf.image.crop_and_resize(x, tf.stack([y0, x0, y0 + hh, x0 + ww], 1), tf.range(b), [H, W])
    gain = tf.random.uniform([b, 1, 1, 1], 0.25, 1.3)
    gamma = tf.random.uniform([b, 1, 1, 1], 0.6, 1.6)
    x = 255.0 * tf.pow(tf.clip_by_value(x / 255.0, 1e-3, 1.0), gamma) * gain
    x = x + tf.random.normal(tf.shape(x), 0.0, 4.0)
    return tf.cast(tf.clip_by_value(x, 0, 255), tf.uint8)


def soft_labels(n, w1=0.5, w2=0.25):
    """Neighbouring frames overlap, so each place shares its label with +-2 frames."""
    y = np.zeros((n, n), np.float32)
    for i in range(n):
        for d, w in ((0, 1.0), (1, w1), (-1, w1), (2, w2), (-2, w2)):
            if 0 <= i + d < n:
                y[i, i + d] = w
    return y / y.sum(1, keepdims=True)


def dataset(x, y, batch=50):
    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(x)).repeat().batch(batch)
    return ds.map(lambda a, b: (augment(a), b)).prefetch(2)


# ---------- model: layers the AKD1000 supports ----------
def build(n_classes):
    with set_akida_version(AkidaVersion.v1):
        inp = keras.Input((H, W, 3), dtype="uint8")
        x = keras.layers.Rescaling(1.0 / 255)(inp)
        x = conv_block(x, 16, (3, 3), strides=2, padding="same", use_bias=False,
                       add_batchnorm=True, relu_activation="ReLU6", name="conv_0")
        x = separable_conv_block(x, 32, (3, 3), pooling="max", use_bias=False,
                                 add_batchnorm=True, relu_activation="ReLU6", name="sep_1")
        x = separable_conv_block(x, 64, (3, 3), pooling="max", use_bias=False,
                                 add_batchnorm=True, relu_activation="ReLU6", name="sep_2")
        x = separable_conv_block(x, 128, (3, 3), pooling="global_avg", use_bias=False,
                                 add_batchnorm=True, relu_activation="ReLU6", name="sep_3")
        x = keras.layers.Flatten()(x)
        x = dense_block(x, n_classes, relu_activation=False, name="places")
        return keras.Model(inp, x)


def fit(model, x, y, steps, lr):
    model.compile(keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, steps)),
                  keras.losses.CategoricalCrossentropy(from_logits=True))
    model.fit(dataset(x, y), steps_per_epoch=steps // 10, epochs=10, verbose=0)


def center(xb):
    oh, ow = (BIG_H - H) // 2, (BIG_W - W) // 2
    return xb[:, oh:oh + H, ow:ow + W]


# ---------- scoring ----------
def smooth(s, k=SMOOTH):
    """Causal mean over the last k frames (done on the host)."""
    c = np.cumsum(np.insert(s.astype(float), 0, 0.0))
    idx = np.arange(1, len(s) + 1)
    lo = np.maximum(idx - k, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def gate_metrics(scores, known):
    """known: the frame comes from a mapped place (the gate should fire)."""
    out = {"auroc": float(roc_auc_score(known, scores))}
    k, u = scores[known], scores[~known]
    for catch in (0.90, 0.95):
        thr = np.quantile(k, 1 - catch)
        out[f"false_wake@{int(catch * 100)}"] = float((u >= thr).mean())
    return out


def recall(pred, known, labels):
    err = np.abs(pred[known] - labels[known])
    return {"recall1_exact": float((err == 0).mean()), "recall1_tol2": float((err <= 2).mean())}


def evaluate(logits, known, labels):
    score = logits.max(1)                      # largest output potential
    r = recall(logits.argmax(1), known, labels)
    r["gate"] = gate_metrics(score, known)
    r["gate_smooth"] = gate_metrics(smooth(score), known)
    return r, score


def patch_norm(g, p=8):
    g = g.astype(np.float32)
    h, w = g.shape[1:]
    g = g.reshape(-1, h // p, p, w // p, p)
    g = (g - g.mean((2, 4), keepdims=True)) / (g.std((2, 4), keepdims=True) + 1e-6)
    return g.reshape(-1, h * w)


# ---------- experiment: two folds, each maps one half of the route ----------
results, curves = {}, {}
for fold, mapped in {"A": np.arange(0, 100), "B": np.arange(100, 200)}.items():
    tf.keras.utils.set_random_seed(0); keras.utils.set_random_seed(0)
    known = np.isin(np.arange(N), mapped)
    labels = np.arange(N) - mapped[0]
    x_tr, y_tr = train_big[mapped], soft_labels(N_MAP)

    t0 = time.time()
    model = build(N_MAP)
    fit(model, x_tr, y_tr, STEPS_FLOAT, 3e-3)
    # Akida 1.0: 8-bit first layer, 4-bit weights and activations, one activation
    # scale per layer (per_tensor_activations). Without the last flag the converted
    # model does not match the Keras model.
    qp = QuantizationParams(input_weight_bits=8, weight_bits=4, activation_bits=4,
                            per_tensor_activations=True)
    qmodel = quantize(model, qparams=qp, samples=center(x_tr), num_samples=N_MAP,
                      batch_size=50, epochs=1)
    fit(qmodel, x_tr, y_tr, STEPS_QAT, 3e-4)   # quantization-aware tuning
    with set_akida_version(AkidaVersion.v1):
        ak = convert(qmodel)
    res = {"train_seconds": time.time() - t0, "params": int(model.count_params())}

    for name, q in queries.items():
        r = {}
        r["float"], s_float = evaluate(model.predict(q, verbose=0), known, labels)
        k4 = qmodel.predict(q, verbose=0)
        r["keras_4bit"], _ = evaluate(k4, known, labels)
        pot = ak.predict(q).reshape(N, -1)
        r["akida"], s_ak = evaluate(pot, known, labels)
        r["akida_vs_keras_top1_agreement"] = float((pot.argmax(1) == k4.argmax(1)).mean())
        # baseline: sum of absolute differences on patch-normalised grey images
        ref = patch_norm(load("day_left", 32, 64, gray=True)[mapped])
        qq = patch_norm(load(name, 32, 64, gray=True))
        d = np.abs(qq[:, None, :] - ref[None, :, :]).mean(2)
        s_sad = -d.min(1)
        r["sad"] = recall(d.argmin(1), known, labels)
        r["sad"]["gate"] = gate_metrics(s_sad, known)
        r["sad"]["gate_smooth"] = gate_metrics(smooth(s_sad), known)
        res[name] = r
        curves[f"{fold}_{name}"] = {"known": known.tolist(), "akida": s_ak.tolist(),
                                    "akida_smooth": smooth(s_ak).tolist(),
                                    "float": s_float.tolist(), "sad": s_sad.tolist(),
                                    "sad_smooth": smooth(s_sad).tolist()}

    # how active is it, and does it fit the chip?
    ak.save(f"{OUT}/gate_{fold}.fbz")
    ak.forward(queries["day_right"])
    print(ak.statistics)
    try:
        ak.map(akida.AKD1000())            # virtual device: checks the fit only
        res["maps_to_AKD1000"] = True
    except Exception as e:
        res["maps_to_AKD1000"] = False
        res["map_error"] = str(e)[:300]
    ak.summary()
    results[fold] = res
    print(fold, json.dumps(res, indent=1), flush=True)

json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
json.dump(curves, open(f"{OUT}/curves.json", "w"))
