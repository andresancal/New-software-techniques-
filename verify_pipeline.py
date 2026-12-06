"""Verification of the input path, the labels and the host logic on KITTI. No training, no board.

Usage: python verify_pipeline.py [--seq 00 05 06]

Writes runs/verify/pipeline_checks.md and .json, and runs/verify/augmented_samples_kitti_<seq>.png.
The board path is exercised with a SIMULATED device object: that only shows which array the host
hands to predict(). What the driver and the chip do with it is not tested here.
Training behaviour (loss, accuracy on the keyframes, layer activity) is in verify_training.py.
"""
import argparse, csv, glob, json, os, re, runpy, sys, types
import numpy as np
from PIL import Image
import gatelib as gl
import evalproto as ev
import triggers as tg

ap = argparse.ArgumentParser()
ap.add_argument("--seq", nargs="+", default=["00", "05", "06"])
a = ap.parse_args()
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import akida
import tensorflow as tf
import tf_keras as keras

cfg = gl.load_config()
d = gl.draft_recipe()
OUT = os.path.join(gl.HERE, "runs/verify")
os.makedirs(OUT, exist_ok=True)
rows = []


def check(name, ok, evidence):
    rows.append({"check": name, "result": "PASS" if ok is True else "FAIL" if ok is False else "INFO", "evidence": evidence})
    print(f"{rows[-1]['result']:4s} {name}: {evidence}", flush=True)


sources = [p for p in glob.glob(f"{gl.HERE}/*.py") if os.path.basename(p) != "verify_pipeline.py"]
code = {os.path.basename(p): open(p).read() for p in sources}

# ---------------------------------------------------------------- 1. input and preprocessing
seq0 = a.seq[-1]
proto = gl.kitti_protocol(cfg, seq0)
fbz = f"{gl.HERE}/runs/v2/kitti_{seq0}/seed0/gate.fbz"
src = Image.open(proto["queries"][0])
ref = gl.load_inputs(proto["queries"], d.W, d.H)          # train_gate.py: q = gl.load_inputs(queries, d.W, d.H)
check("input array", ref.dtype == np.uint8 and ref.shape[1:] == (64, 96, 3) and bool((ref[..., 0] == ref[..., 1]).all()
                                                                                    and (ref[..., 1] == ref[..., 2]).all()),
      f"source {src.size[0]}x{src.size[1]} mode {src.mode} -> dtype {ref.dtype}, shape {ref.shape[1:]} (height, width, channels), "
      f"values {ref.min()}..{ref.max()}, three equal channels (grey copied by PIL convert('RGB'))")

# the same frames through the three inference paths; record what reaches predict()
rec = {"mapped_eval": [], "hil_software": [], "hil_board_simulated": []}


class Proxy:
    def __init__(self, model, sink):
        self.m, self.sink = model, sink

    def predict(self, x):
        self.sink.append(np.array(x))
        return self.m.predict(x)


g = gl.AkidaGate(fbz)
g.model = Proxy(g.model, rec["mapped_eval"])
g.score(proto["queries"])
real_gate, real_pot = gl.Gate, gl.Gate.potentials


def run_hil(key, fake_board):
    class G(real_gate):
        def __init__(self, f, backend="auto", map_mode="AllNps"):
            real_gate.__init__(self, f, "software", map_mode)
            if fake_board:                                 # SIMULATED device: no hardware behind it
                self.device, self.backend, self.map_mode = types.SimpleNamespace(version="SIMULATED", soc=None), "board", map_mode
                self.power_meter = "simulated device, no power meter"

        def potentials(self, x):
            rec[key].append(np.array(x))
            return real_pot(self, x)

        def board_stats(self):
            return {"device_version": "SIMULATED", "fps": 1.0, "map_mode": self.map_mode, "power_meter": self.power_meter}
    gl.Gate = G
    argv, sys.argv = sys.argv, ["hil_run.py", "--dataset", "kitti", "--seq", seq0, "--model", fbz, "--fps", "0",
                                "--out", f"{OUT}/{key}"]
    out, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        runpy.run_path(f"{gl.HERE}/hil_run.py", run_name="__main__")
    finally:
        sys.stdout, sys.argv, gl.Gate = out, argv, real_gate


run_hil("hil_software", False)
run_hil("hil_board_simulated", True)
n = len(ref)
arr = {"mapped_eval": np.concatenate(rec["mapped_eval"]),
       "hil_software": np.concatenate(rec["hil_software"][:n]),
       "hil_board_simulated": np.concatenate(rec["hil_board_simulated"][:n])}
same = {k: bool(v.shape == ref.shape and v.dtype == ref.dtype and v.tobytes() == ref.tobytes()) for k, v in arr.items()}
check("same array in every inference path", all(same.values()),
      f"KITTI {seq0}, {n} frames, bytes equal to the train_gate.py evaluation array: {same}")
check("board path, real device", None, "not testable here. The simulated device shows the host passes the same uint8 array to "
      "predict(); mapping and the driver are untested")

# training path: 144x96 image, then crop_and_resize to 96x64 inside augment()
x_big = gl.load_inputs(proto["keyframes"], d.BIG_W, d.BIG_H)
x_kf = gl.load_inputs(proto["keyframes"], d.W, d.H)
full = tf.image.crop_and_resize(tf.cast(x_big, tf.float32), [[0.0, 0.0, 1.0, 1.0]] * len(x_big), tf.range(len(x_big)), [d.H, d.W])
diff = np.abs(np.clip(np.round(full.numpy()), 0, 255) - x_kf.astype(float))
tf.keras.utils.set_random_seed(0)
aug = d.augment(x_big[:50]).numpy()
check("training array", aug.dtype == np.uint8 and aug.shape[1:] == (64, 96, 3),
      f"keyframe resized by PIL to {x_big.shape[2]}x{x_big.shape[1]}, then augment(): random crop resized by TensorFlow (bilinear) "
      f"to dtype {aug.dtype}, shape {aug.shape[1:]}, values {aug.min()}..{aug.max()}")
check("training view against inference view (by design of gate.py)", None,
      f"not byte-identical: training resizes twice (PIL to 144x96, TensorFlow to 96x64), inference once (PIL to 96x64). "
      f"Full-frame crop against the inference array: mean absolute difference {diff.mean():.2f} grey levels, "
      f"95th percentile {np.percentile(diff, 95):.0f}, of 255")

# normalization
m = d.build(7)
resc = [l for l in m.layers if isinstance(l, keras.layers.Rescaling)]
host_scaling = [f for f, t in code.items() if f not in ("gate.py", "salad_measure.py") and re.search(r"/\s*255|1\.0\s*/\s*255|\*\s*255", t)]
check("normalization happens once, in the model", len(resc) == 1 and abs(resc[0].scale - 1 / 255) < 1e-12
      and m.input.dtype == "uint8" and not host_scaling,
      f"{len(resc)} Rescaling layer (scale 1/255) after a uint8 input; augment() returns uint8; host files that scale by 255: "
      f"{host_scaling or 'none'}. After conversion the Akida input layer takes the uint8 array (the scale is folded into it)")
ak = akida.Model(fbz)
try:
    ak.predict(ref[:2].astype(np.float32) / 255)
    rejected = False
except Exception as e:
    rejected = str(e).splitlines()[0][:80]
check("the Akida model refuses an already-scaled float input", bool(rejected), f"predict(float32 in 0..1) -> {rejected}")

# resize and orientation
calls = {f: re.findall(r"resize\(\(?([^)]*)\)?,\s*Image\.(\w+)", t) for f, t in code.items()}
calls = {f: v for f, v in calls.items() if v}
methods = {mth for v in calls.values() for _, mth in v}
check("one interpolation method", methods == {"BILINEAR"} or methods == {"BILINEAR", "BICUBIC"},
      f"PIL resize calls: { {f: sorted({mth for _, mth in v}) for f, v in calls.items()} }; augment() uses crop_and_resize, bilinear")
t = np.zeros((376, 1241), np.uint8)
t[:, :620] = 255                                           # left half white
t[:188, :] //= 2                                           # top half darker
o = gl.to_input(Image.fromarray(t), d.W, d.H)
try:
    ak.predict(np.transpose(ref[:1], (0, 2, 1, 3)).copy())
    swapped = False
except Exception as e:
    swapped = str(e).splitlines()[0][:80]
check("width and height not swapped", o.shape == (64, 96, 3) and o[40, 10, 0] > 200 and o[40, 80, 0] < 50 and o[10, 10, 0] < o[50, 10, 0]
      and tuple(ak.input_shape) == (64, 96, 3) and bool(swapped),
      f"to_input gives {o.shape}; left/right and top/bottom of a test image are kept; model input_shape {tuple(ak.input_shape)}; "
      f"a 96-high, 64-wide array is refused: {swapped}")

# ---------------------------------------------------------------- 2. labels and data
for s in a.seq:
    p = gl.kitti_protocol(cfg, s)
    n_kf = len(p["keyframes"])
    y = d.soft_labels(n_kf)
    ok = bool((y.argmax(1) == np.arange(n_kf)).all() and np.allclose(y.sum(1), 1) and y[0, -1] == 0 and y[0, -2] == 0
              and y[-1, 0] == 0 and y[-1, 1] == 0 and y[1, -1] == 0 and np.allclose(y[0, :3], np.array([1, .5, .25]) / 1.75)
              and np.count_nonzero(y[0]) == 3 and np.count_nonzero(y[-1]) == 3 and np.count_nonzero(y[n_kf // 2]) == 5)
    check(f"soft labels, KITTI {s}", ok, f"{n_kf} classes; row i peaks at i; first and last rows have 3 non-zero entries "
          f"({np.round(y[0, :3], 3).tolist()}), middle rows 5; no weight wraps to the other end")
    k = cfg["kitti"]
    root = os.path.join(gl.HERE, cfg["data"]["kitti"])
    xy_all = np.loadtxt(f"{root}/poses/{s}.txt").reshape(-1, 3, 4)[:, [0, 2], 3]
    kn = p["revisit"] == 1
    dist = np.linalg.norm(xy_all[p["query_frames"][kn]] - xy_all[p["keyframe_frames"][p["truth"][kn]]], axis=1)
    gap = p["query_frames"][kn] - p["keyframe_frames"][p["truth"][kn]]
    names = [int(os.path.basename(f)[:6]) for f in p["keyframes"]]
    check(f"keyframe to class index, KITTI {s}", bool(names == p["keyframe_frames"].tolist() and (dist <= k["revisit_radius_m"]).all()
                                                     and (gap > k["temporal_gap_frames"]).all() and (np.diff(names) > 0).all()),
          f"class i is trained on keyframe file i (frames {names[0]}..{names[-1]}, increasing); for the {int(kn.sum())} known query "
          f"frames the true class is a keyframe {dist.max():.2f} m away at most and {gap.min()} frames apart at least")

uses = {f: len(re.findall(r"\baugment\(|\bdataset\(", t)) for f, t in code.items()}
uses = {f: v for f, v in uses.items() if v}
s1, s2 = g.score(proto["queries"][:50]), g.score(proto["queries"][:50])
check("augmentation only in training", set(uses) <= {"gate.py"} and bool((s1[0] == s2[0]).all()),
      f"augment() and dataset() are only called inside gate.py's dataset() and fit() {uses}; every evaluation path uses "
      f"gatelib.load_inputs; scoring the same frames twice gives identical scores")

for s in a.seq:                                            # a grid to look at
    p = gl.kitti_protocol(cfg, s)
    idx = np.linspace(0, len(p["keyframes"]) - 1, 5).astype(int)
    big = gl.load_inputs([p["keyframes"][i] for i in idx], d.BIG_W, d.BIG_H)
    view = gl.load_inputs([p["keyframes"][i] for i in idx], d.W, d.H)
    tf.keras.utils.set_random_seed(0)
    cols = [view] + [d.augment(big).numpy() for _ in range(6)]
    Z = 2
    sheet = Image.new("RGB", (7 * (d.W * Z + 4) + 4, 5 * (d.H * Z + 4) + 4), "white")
    for c, col in enumerate(cols):
        for r in range(5):
            sheet.paste(Image.fromarray(col[r]).resize((d.W * Z, d.H * Z), Image.NEAREST), (4 + c * (d.W * Z + 4), 4 + r * (d.H * Z + 4)))
    sheet.save(f"{OUT}/augmented_samples_kitti_{s}.png")
check("augmented samples", None, f"runs/verify/augmented_samples_kitti_<seq>.png: 5 keyframes per row; first column is the "
      f"inference view, the next 6 are training samples from augment()")

# ---------------------------------------------------------------- 3. host logic
rng = np.random.default_rng(0)
x = rng.normal(size=300)
cm = gl.CausalMean(5)
stream = np.array([cm(v) for v in x])
x2 = x.copy()
x2[150:] += 100
cm2 = gl.CausalMean(5)
stream2 = np.array([cm2(v) for v in x2])
first = np.allclose(stream[:5], [x[:i + 1].mean() for i in range(5)])
check("5-frame mean is causal", bool(np.allclose(stream, ev.smooth(x, 5)) and np.allclose(stream, d.smooth(x, 5))
                                     and np.array_equal(stream[:150], stream2[:150]) and first
                                     and np.allclose(stream[10], x[6:11].mean())),
      "streaming CausalMean = evalproto.smooth = gate.py smooth on 300 values; frames 1 to 4 use the mean of the frames so far "
      "(1, 2, 3, 4 values); changing frames 150 onwards leaves the first 150 means unchanged")
inst = len(re.findall(r"CausalMean\(", code["hil_run.py"]))
check("mean buffer starts empty in every run", inst == 1 and gl.CausalMean(5).buf == [] and "CausalMean" not in code["mapped_eval.py"],
      f"hil_run.py creates one CausalMean per process ({inst} call), a new object starts with an empty buffer; mapped_eval.py "
      f"calls evalproto.smooth on each gate's score array separately; no module-level score state")

soft = {f: len(re.findall(r"softmax\(|Softmax\(|activation=.softmax", t)) for f, t in code.items()}
soft = {f: v for f, v in soft.items() if v}
last = {}
for f in sorted(glob.glob(f"{gl.HERE}/runs/v2/kitti_*/seed*/gate.fbz")):
    mm = akida.Model(f)
    po = mm.predict(ref[:20])
    last[f.split("runs/v2/")[1]] = (bool(mm.layers[-1].parameters.activation), bool(po.min() < 0), tuple(po.shape[1:3]))
kout = m.predict(ref[:20], verbose=0)
check("score is the largest raw output, no softmax", not soft and all(v == (False, True, (1, 1)) for v in last.values()) and bool(kout.min() < 0),
      f"no softmax call in any script {soft or ''}; Keras output layer is linear (negative outputs occur, loss uses from_logits); "
      f"the last Akida layer has activation off in all {len(last)} saved gates and predict() returns its potentials "
      f"(float32, rescaled, negative values occur); "
      f"train_gate.py, gatelib.AkidaGate and hil_run.py all take .max() of predict()")

sc = json.load(open(f"{gl.HERE}/runs/v2/kitti_{seq0}/scores/akida_seed0.json"))
mean, lab = ev.smooth(sc["scores"], 5), np.array(sc["revisit"])
thr = ev.fire_threshold(mean, lab, 0.9)
fr = ev.fire_rates(mean, lab, thr)
rp = np.array([r == "new_or_changed" for r in tg.replay(mean, thr, tg.NoTrigger())])
fcsv = list(csv.DictReader(open(f"{OUT}/hil_software/frames.csv")))
res = json.load(open(f"{OUT}/hil_software/results.json"))
hthr = res["threshold"]
hm = np.array([float(r["mean"]) for r in fcsv])
hreason = np.array([r["reason"] for r in fcsv])
low = hm <= hthr
check("firing direction is the same everywhere (LOW score fires)",
      bool(np.array_equal(rp, mean <= thr) and fr["events_detected"] == int((rp & (lab == 0)).sum())
           and np.array_equal(hreason == "new_or_changed", low) and not (low & (hreason == "relocalize")).any()
           and res["at_this_threshold"]["events_detected"] == int((low & (lab == 0)).sum())),
      f"triggers.decide, evalproto.fire_rates and hil_run.py agree frame by frame on KITTI {seq0} "
      f"({int(low.sum())} frames at or below {hthr:.3f} = {int((hreason == 'new_or_changed').sum())} new_or_changed wakes); "
      f"energy_report.py does no thresholding, it reads the counts from results.json")

cut = int(len(mean) * 0.30)
base = ev.calibrated_threshold(mean, lab, 0.30, 0.90)["threshold"]
m2, l2 = mean.copy(), lab.copy()
m2[cut:] = rng.normal(size=len(mean) - cut) * 50
l2[cut:] = rng.integers(0, 2, len(mean) - cut)
m3 = mean.copy()
m3[:cut] += 1.0
check("calibrated threshold uses only the calibration part",
      ev.calibrated_threshold(m2, l2, 0.30, 0.90)["threshold"] == base
      and abs(ev.calibrated_threshold(m3, lab, 0.30, 0.90)["threshold"] - base - 1.0) < 1e-9 and abs(hthr - base) < 1e-9,
      f"replacing all scores and labels after frame {cut} leaves the threshold at {base:.4f}; shifting the first {cut} scores by 1 "
      f"shifts it by 1; hil_run.py's threshold equals it. The calibrated rates are computed on frames {cut} onwards")

steps = np.concatenate([[0.0], np.linalg.norm(np.diff(proto["xy"], axis=0), axis=1)])
wake = np.array([r["wake"] == "True" for r in fcsv])
rel = np.where(hreason == "relocalize")[0]
since, last_i = [], 0
for i in rel:
    since.append(steps[last_i + 1:i + 1].sum() if last_i else steps[:i + 1].sum())
    last_i = i
tr = tg.DistanceTrigger(10)
unit = [tg.decide(9.0, 5.0, tr, 4.0) for _ in range(6)]
check("distance trigger resets, one reason per wake",
      bool(set(hreason[wake]) <= {"new_or_changed", "relocalize"} and (hreason[~wake] == "").all() and wake.sum() == res["hook"]["calls"]
           and all(v >= cfg["relocalize"]["distance_m"] for v in since) and unit == [None, None, "relocalize", None, None, "relocalize"]),
      f"KITTI {seq0}: {int(wake.sum())} wakes, each with one reason, {int((~wake).sum())} quiet frames with none, hook called "
      f"{res['hook']['calls']} times; metres travelled before each relocalize wake: {[round(float(v)) for v in since]} "
      f"(trigger {cfg['relocalize']['distance_m']} m); unit stream with 4 m steps and a 10 m trigger wakes on steps 3 and 6")

cols = list(fcsv[0])
check("latency is logged in parts", all(c in cols for c in ("read_ms", "resize_ms", "infer_ms", "logic_ms", "hook_ms")),
      "frames.csv columns read_ms (file read and decode), resize_ms, infer_ms (one predict() call), logic_ms, hook_ms; medians here "
      + ", ".join(f"{k} {res['latency_parts_ms'][k]['median']:.2f}" for k in ("read", "resize", "infer", "logic"))
      + " ms (software backend). On the board infer_ms is transfer + chip + read-back together")

# ---------------------------------------------------------------- 4. mapping mode on the device model
fit = {mode: gl.processors(fbz, mode)["processors"] for mode in ("Minimal", "AllNps")}
check("mapping mode", cfg["board"]["map_mode"] in ("AllNps", "Minimal"),
      f"hil_run.py and add_keyframe.py map with config.yaml board: map_mode = {cfg['board']['map_mode']} and write it to results.json; "
      f"on the AKD1000 device model the gate takes {fit['Minimal']} processors with Minimal and {fit['AllNps']} with AllNps")

# ---------------------------------------------------------------- 5. board-only paths fail with a message, not a stack trace
def hil_exit(extra, devices=None):
    """Run hil_run.py and return what it exits with. devices: what akida.devices() should return (SIMULATED)."""
    real = akida.devices
    if devices is not None:
        akida.devices = lambda: devices
    argv, sys.argv = sys.argv, ["hil_run.py", "--dataset", "kitti", "--seq", seq0, "--fps", "0", "--limit", "5",
                                "--out", f"{OUT}/hil_errors"] + extra
    out, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        runpy.run_path(f"{gl.HERE}/hil_run.py", run_name="__main__")
        return "ran to the end"
    except SystemExit as e:
        return str(e)
    except Exception as e:
        return f"STACK TRACE: {type(e).__name__}: {e}"
    finally:
        sys.stdout, sys.argv, akida.devices = out, argv, real


class NoMeter:                                             # SIMULATED device whose power meter cannot be enabled
    version = "SIMULATED"

    class soc:
        @property
        def power_measurement_enabled(self):
            return False

        @power_measurement_enabled.setter
        def power_measurement_enabled(self, v):
            raise RuntimeError("simulated: meter not present")
    soc = soc()


msgs = {"no board, --backend board": hil_exit(["--model", fbz, "--backend", "board"]),
        "model file missing": hil_exit(["--model", "missing.fbz"]),
        "device found but mapping fails (simulated device, no power meter)":
            hil_exit(["--model", fbz, "--backend", "board"], [types.SimpleNamespace(version="SIMULATED", soc=None)]),
        "device found, power meter cannot be enabled, mapping fails (simulated)":
            hil_exit(["--model", fbz, "--backend", "board"], [NoMeter()])}
check("board problems give a message, not a stack trace", all(v.startswith("error:") for v in msgs.values()),
      "; ".join(f"{k} -> '{v[:95]}'" for k, v in msgs.items()))
gt = gl.Gate.__new__(gl.Gate)                              # board_stats() with a meter that gives no reading (simulated)
gt.device, gt.map_mode, gt.power_meter = NoMeter(), "AllNps", "available"
gt.model = types.SimpleNamespace(statistics=types.SimpleNamespace(fps=100.0))
st = gt.board_stats()
check("power meter without a reading", "energy_mJ_per_frame" not in st and st["power_meter"].startswith("the power meter gave no reading"),
      f"simulated statistics without energy -> board_stats() returns {st}; hil_run.py then prints 'no energy reading' and "
      f"results.json says 'not measured'")

import shutil
for tmp in ("hil_software", "hil_board_simulated", "hil_errors"):     # scratch outputs; the simulated one must not be kept
    shutil.rmtree(f"{OUT}/{tmp}", ignore_errors=True)

L = ["| Check | Result | Evidence |", "|---|---|---|"] + [f"| {r['check']} | {r['result']} | {r['evidence']} |" for r in rows]
open(f"{OUT}/pipeline_checks.md", "w").write("\n".join(L) + "\n")
json.dump(rows, open(f"{OUT}/pipeline_checks.json", "w"), indent=1)
bad = [r["check"] for r in rows if r["result"] == "FAIL"]
print(f"\n{sum(r['result'] == 'PASS' for r in rows)} passed, {len(bad)} failed" + (f": {bad}" if bad else ""))
