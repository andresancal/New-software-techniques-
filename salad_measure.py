"""Measure the heavy descriptor (SALAD, DINOv2 ViT-B/14) on the GPU: energy and time per frame.

Run this on the machine with the GPU, on the same frames the gate saw.

Setup (once):
  git clone https://github.com/serizba/salad ../salad
  pip install -r requirements-gpu.txt
The DINOv2 code and weights are fetched by torch.hub on the first run
(github.com/facebookresearch/dinov2 and dl.fbaipublicfiles.com), and the SALAD
checkpoint dino_salad.ckpt (352 MB) from the SALAD GitHub release.
If torch.hub cannot reach GitHub: git clone https://github.com/facebookresearch/dinov2 ../dinov2
and add --dinov2-repo ../dinov2

Usage:
  python salad_measure.py --salad-repo ../salad --dataset kitti --seq 06 --out runs/salad_kitti_06
  python salad_measure.py --salad-repo ../salad --dataset gardens --fold A --query day_right --out runs/v2/salad_gardens_A
  python salad_measure.py --salad-repo ../salad --dataset cold2 --fold A --query seq1_cloudy3 --out runs/v2/salad_cold2_A
  python salad_measure.py --salad-repo ../salad --dataset stlucia_mv --fold A --query 100909_0845 --out runs/v2/salad_stlucia_mv_A
  python salad_measure.py --salad-repo ../salad --dataset kitti --seq 06 --size 126 --out runs/salad_126_kitti_06
  python salad_measure.py ... --device cpu        # checks the script only: energy is not measured on the CPU

Frames are processed one at a time, as the gate would wake the descriptor.
GPU power is read from the NVIDIA driver (NVML). Two energies are reported:
  energy_mJ_per_frame             all GPU energy while the descriptor runs / frames
  energy_above_idle_mJ_per_frame  the same after subtracting the idle power measured just before

Writes to --out:
  salad_results.json   energy and time per frame, GPU, image size, Recall@1 of SALAD on the revisits
  descriptors.npz      descriptors of the keyframes and of the query frames (for other_gates.py --descriptors)
"""
import argparse, json, os, sys, threading, time
import numpy as np
from PIL import Image
import gatelib as gl
import evalproto as ev

CKPT_URL = "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

ap = argparse.ArgumentParser()
ap.add_argument("--salad-repo", required=True, help="path of a clone of github.com/serizba/salad")
ap.add_argument("--ckpt", help="dino_salad.ckpt, downloaded if not given")
ap.add_argument("--dinov2-repo", help="local clone of github.com/facebookresearch/dinov2, for a machine where torch.hub cannot reach GitHub")
ap.add_argument("--dataset", default="kitti", choices=["kitti", "gardens", "stlucia", "stlucia_mv", "cold2"])
ap.add_argument("--seq", default="06")
ap.add_argument("--fold", default="A", help="gardens, stlucia: the fold; cold2: the split of the rooms")
ap.add_argument("--views", default="all", help="cold2: the setting (1, all, all_notmap); the keyframes are the same in all")
ap.add_argument("--query", default=None, help="gardens: day_right (default) or night_right; stlucia: a traverse name")
ap.add_argument("--size", type=int, default=322, help="square input side, a multiple of 14, at least 126 (SALAD's evaluation uses 322)")
ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
ap.add_argument("--idle-seconds", type=float, default=5.0)
ap.add_argument("--limit", type=int, default=None, help="only the first n query frames")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert a.size % 14 == 0, "--size must be a multiple of 14"
assert (a.size // 14) ** 2 > 64, "--size must be at least 126: SALAD needs more than 64 patches (its number of clusters)"

import torch
if a.dinov2_repo:                               # SALAD asks torch.hub for DINOv2: serve it from the local clone.
    _hub_load = torch.hub.load                  # pretrained=False is safe: dino_salad.ckpt holds every weight
    torch.hub.load = lambda repo, *args, **kw: (                          # and is loaded with strict=True below.
        _hub_load(a.dinov2_repo, *args, source="local", pretrained=False, **kw)
        if repo == "facebookresearch/dinov2" else _hub_load(repo, *args, **kw))
sys.path.insert(0, os.path.abspath(a.salad_repo))
from models import helper                       # SALAD's own model code


class Salad(torch.nn.Module):
    """Same modules and arguments as hubconf.dinov2_salad, without the training wrapper."""

    def __init__(self):
        super().__init__()
        self.backbone = helper.get_backbone("dinov2_vitb14", {"num_trainable_blocks": 4, "return_token": True,
                                                              "norm_layer": True})
        self.aggregator = helper.get_aggregator("SALAD", {"num_channels": 768, "num_clusters": 64,
                                                          "cluster_dim": 128, "token_dim": 256})

    def forward(self, x):
        return self.aggregator(self.backbone(x))


def tensor(path):
    x = np.asarray(Image.open(path).convert("RGB").resize((a.size, a.size), Image.BILINEAR), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))[None]


class PowerMeter:
    """GPU power from NVML, sampled in a thread. Uses the driver's energy counter when it has one."""

    def __init__(self):
        import pynvml
        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        self.name = pynvml.nvmlDeviceGetName(self.h)
        self.name = self.name.decode() if isinstance(self.name, bytes) else self.name
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.counter = True
        except Exception:
            self.counter = False

    def watts(self):
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def start(self):
        self.samples, self.run = [], True
        self.e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.counter else None
        self.t0 = time.perf_counter()

        def loop():
            while self.run:
                self.samples.append(self.watts())
                time.sleep(0.02)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Returns (seconds, joules, mean watts)."""
        self.run = False
        self.thread.join()
        dt = time.perf_counter() - self.t0
        mean_w = float(np.mean(self.samples)) if self.samples else float("nan")
        if self.counter:
            return dt, (self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) - self.e0) / 1000.0, mean_w
        return dt, mean_w * dt, mean_w


cfg = gl.load_config()
proto = gl.get_protocol(cfg, a.dataset, fold=a.fold, query=a.query, seq=a.seq, views=a.views)
queries = proto["queries"][:a.limit] if a.limit else proto["queries"]
os.makedirs(a.out, exist_ok=True)
dev = torch.device(a.device)
if a.device == "cuda" and not torch.cuda.is_available():
    raise SystemExit("no CUDA GPU found. Use --device cpu only to check that the script runs.")

model = Salad()
state = torch.load(a.ckpt, map_location="cpu") if a.ckpt else torch.hub.load_state_dict_from_url(CKPT_URL, map_location="cpu")
model.load_state_dict(state, strict=True)
model = model.eval().to(dev)
sync = torch.cuda.synchronize if a.device == "cuda" else (lambda: None)


@torch.no_grad()
def describe(paths, times=None):
    out = []
    for p in paths:
        x = tensor(p).to(dev)
        sync()
        t0 = time.perf_counter()
        d = model(x)
        sync()
        if times is not None:
            times.append(time.perf_counter() - t0)
        out.append(d[0].float().cpu().numpy())
    return np.stack(out)


kf = describe(proto["keyframes"])                         # also warms the GPU up
meter = PowerMeter() if a.device == "cuda" else None
idle_w = None
if meter:
    time.sleep(1.0)
    meter.start()
    time.sleep(a.idle_seconds)
    _, _, idle_w = meter.stop()
    meter.start()
times = []
q = describe(queries, times)
seconds, joules, mean_w = meter.stop() if meter else (float(np.sum(times)), None, None)
n = len(queries)

sim = q @ kf.T
truth, revisit = proto["truth"][:n], proto["revisit"][:n]
res = {
    "descriptor": "SALAD (DINOv2 ViT-B/14, dino_salad.ckpt)", "descriptor_dim": int(q.shape[1]),
    "protocol": proto["name"], "frames": n, "input": [a.size, a.size], "batch": 1, "precision": "float32",
    "device": meter.name if meter else "cpu", "torch": torch.__version__,
    "time_ms_per_frame": {"mean": 1e3 * float(np.mean(times)), "median": 1e3 * float(np.median(times)),
                          "what": "model forward only, synchronised; image loading and resizing not included"},
    "wall_seconds": seconds,
    "energy_mJ_per_frame": 1e3 * joules / n if joules is not None else ev.NOT_MEASURED + ": no GPU",
    "energy_above_idle_mJ_per_frame": 1e3 * (joules - idle_w * seconds) / n if joules is not None else ev.NOT_MEASURED + ": no GPU",
    "idle_power_W": idle_w, "mean_power_W": mean_w,
    "energy_method": ("NVML energy counter" if meter.counter else "NVML power sampled every 20 ms") if meter else None,
    "energy_covers": "the whole query loop, including loading and resizing each image on the host",
    "recall1_within_2_on_revisits": ev.recall_at_1(sim.argmax(1), truth, revisit, cfg["gate"]["recall_tolerance"]),
}
np.savez_compressed(f"{a.out}/descriptors.npz", keyframes=kf, queries=q, size=a.size)
json.dump(res, open(f"{a.out}/salad_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print("written:", a.out)
