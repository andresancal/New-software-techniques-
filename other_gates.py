"""The gates the Akida gate is compared with. Same interface, same protocol.

  Sad    sum of absolute differences on patch-normalised 64x32 grey images (the draft's baseline)
  Tempo  a VPRTempo-style spiking network: one spike per pixel whose amplitude codes its timing,
         a feature layer trained with an STDP-like rule, one output neuron per keyframe trained
         with a supervised delta rule (after Hines et al., ICRA 2024). Written from the paper's
         description. It is not the authors' code.
  Hog    low-resolution descriptor distance: gradient-orientation histograms on a 64x32 grey image
  Stored low-resolution descriptor distance from descriptors saved by salad_measure.py
         (SALAD at 126x126, its lowest usable size)

Every gate has fit(keyframes) and score(frames) -> (score per frame, best keyframe per frame).
Frames are image paths or PIL images. A higher score means "more like a stored keyframe".

Usage (writes the per-gate score files of the first tables):
  python other_gates.py --dataset kitti --seq 06 --out runs/x
"""
import argparse, os, time
import numpy as np
from PIL import Image
import gatelib as gl
import evalproto as ev


def grey(items, w, h):
    return np.stack([np.asarray((i if isinstance(i, Image.Image) else Image.open(i)).convert("L")
                                .resize((w, h), Image.BILINEAR)) for i in items]).astype(np.float32)


def patch_norm(g, p=8):
    """Zero mean and unit deviation inside each p x p patch (as in gate.py)."""
    n, h, w = g.shape
    g = g.reshape(n, h // p, p, w // p, p)
    g = (g - g.mean((2, 4), keepdims=True)) / (g.std((2, 4), keepdims=True) + 1e-6)
    return g.reshape(n, h, w)


class Sad:
    key, label = "sad", "SAD on 64x32 grey"

    def fit(self, keyframes):
        self.ref = patch_norm(grey(keyframes, 64, 32)).reshape(len(keyframes), -1)
        return self

    def score(self, items):
        q = patch_norm(grey(items, 64, 32)).reshape(len(items), -1)
        d = np.concatenate([np.abs(q[i:i + 64, None, :] - self.ref[None]).mean(2) for i in range(0, len(q), 64)])
        return -d.min(1), d.argmin(1)


def tempo_encode(items):
    """56x56 grey, patch-normalised, pooled to 28x28: 784 spike amplitudes in 0..1."""
    g = patch_norm(grey(items, 56, 56), 7)
    g = g.reshape(len(items), 28, 2, 28, 2).mean((2, 4))
    return (np.clip(g, -2, 2) / 4 + 0.5).reshape(len(items), -1)


class Tempo:
    label = "VPRTempo-style network"

    def __init__(self, seed=0, n_in=784, n_feat=1568):
        self.seed, self.n_in, self.n_feat, self.key = seed, n_in, n_feat, f"vprtempo_seed{seed}"

    def features(self, x):
        return np.clip(x @ self.w1 * 8 - self.theta, 0, 0.9)

    def fit(self, keyframes, epochs_feature=4, epochs_output=30, lr1=0.002, lr_theta=0.02, lr2=0.05, target=0.25):
        r = np.random.default_rng(self.seed)
        exc = (r.random((self.n_in, self.n_feat)) < 0.10) * r.random((self.n_in, self.n_feat))
        inh = (r.random((self.n_in, self.n_feat)) < 0.50) * r.random((self.n_in, self.n_feat))
        self.w1 = exc / exc.sum(0) - inh / inh.sum(0)          # balanced input to every feature neuron
        plastic = exc > 0
        self.theta = np.zeros(self.n_feat)
        x = tempo_encode(keyframes)
        n = len(x)
        for _ in range(epochs_feature):                        # STDP-like rule with threshold homeostasis
            for i in r.permutation(n):
                f = self.features(x[i:i + 1])[0]
                self.w1 += lr1 * plastic * np.outer(x[i], f * (0.5 - f))
                self.w1 = np.where(plastic, np.maximum(self.w1, 0), self.w1)
                self.theta += lr_theta * ((f > 0) - target)
        f_all = self.features(x)
        self.w2 = np.zeros((self.n_feat, n))
        goal = 0.9 * np.eye(n)
        for _ in range(epochs_output):                         # supervised delta rule, one neuron per keyframe
            for i in r.permutation(n):
                out = np.clip(f_all[i] @ self.w2, 0, 0.9)
                self.w2 += lr2 * np.outer(f_all[i], goal[i] - out)
        return self

    def score(self, items):
        pot = self.features(tempo_encode(items)) @ self.w2
        return pot.max(1), pot.argmax(1)


def hog(items, w=64, h=32, cell=8, bins=9):
    g = grey(items, w, h)
    gy, gx = np.gradient(g, axis=(1, 2))
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    b = np.minimum((ang / np.pi * bins).astype(int), bins - 1)
    out = np.zeros((len(g), h // cell, w // cell, bins), np.float32)
    for k in range(bins):
        out[..., k] = (mag * (b == k)).reshape(len(g), h // cell, cell, w // cell, cell).sum((2, 4))
    out = out.reshape(len(g), -1)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-6)


def cosine_gate(ref, qry):
    """Score = cosine similarity to the closest stored keyframe descriptor."""
    ref = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-9)
    qry = qry / (np.linalg.norm(qry, axis=1, keepdims=True) + 1e-9)
    sim = qry @ ref.T
    return sim.max(1), sim.argmax(1)


class Hog:
    key, label = "lowres_hog", "Low-resolution descriptor distance, HOG 64x32"

    def fit(self, keyframes):
        self.ref = hog(keyframes)
        return self

    def score(self, items):
        return cosine_gate(self.ref, hog(items))


class Stored:
    """Descriptors computed elsewhere (salad_measure.py). Only for the protocol they were computed on."""

    def __init__(self, npz):
        z = np.load(npz)
        self.kf, self.q, self.size = z["keyframes"], z["queries"], int(z["size"])
        self.key = f"lowres_salad{self.size}"
        self.label = f"Low-resolution descriptor distance, SALAD at {self.size}x{self.size}"

    def scores_for(self, proto):
        assert len(self.kf) == len(proto["keyframes"]) and len(self.q) == len(proto["queries"]), \
            "the descriptor file was not computed on this protocol"
        return cosine_gate(self.kf, self.q)


def ms_per_frame(gate, paths, n=200):
    """Host CPU time of score() per frame, on images already decoded (resize, features and matching included)."""
    imgs = []
    for p in paths[:n]:
        im = Image.open(p)
        im.load()
        imgs.append(im)
    gate.score(imgs[:8])
    t0 = time.perf_counter()
    gate.score(imgs)
    return 1e3 * (time.perf_counter() - t0) / len(imgs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="kitti", choices=["kitti", "gardens"])
    ap.add_argument("--seq", default="06")
    ap.add_argument("--fold", default="A")
    ap.add_argument("--query", default="day_right")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = gl.load_config()
    proto = gl.get_protocol(cfg, a.dataset, fold=a.fold, query=a.query, seq=a.seq)
    os.makedirs(a.out, exist_ok=True)
    g, rows = cfg["gate"], []
    for gate in (Sad(), Tempo(0), Hog()):
        scores, pred = gate.fit(proto["keyframes"]).score(proto["queries"])
        ev.save_scores(f"{a.out}/scores_{gate.key}.json", gate.label, proto, scores, pred, {"energy": ev.NOT_MEASURED})
        rows.append((gate.label, ev.evaluate(scores, proto["revisit"], pred, proto["truth"], k=g["smooth_frames"],
                                             caught=g["revisits_caught"], tolerance=g["recall_tolerance"])))
    print(ev.table(rows))
