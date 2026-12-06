"""One table for every gate, scored with the same protocol.

Usage:
  python compare_gates.py runs/kitti_06/scores_*.json --out runs/kitti_06
  python compare_gates.py runs/kitti_06/scores_*.json --out runs/kitti_06 \
      --descriptor-mJ 850 --gate-mJ "akida gate (board backend)=1.1"

Each scores_*.json comes from hil_run.py, train_gate.py, gate_pretrained.py or other_gates.py.
Energy per detected revisit needs two measured numbers: the descriptor's energy per frame
(--descriptor-mJ or --salad-results) and the gate's energy per frame (--gate-mJ name=value,
repeatable). A gate without a measured energy shows "not measured".

Writes gates_table.md and gates_table.json to --out.
"""
import argparse, json, os
import evalproto as ev
import gatelib as gl

ap = argparse.ArgumentParser()
ap.add_argument("scores", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--descriptor-mJ", type=float, default=None)
ap.add_argument("--salad-results")
ap.add_argument("--gate-mJ", action="append", default=[], help='"gate name=mJ per frame"')
a = ap.parse_args()

g = gl.load_config()["gate"]
ed = json.load(open(a.salad_results))["energy_mJ_per_frame"] if a.salad_results else a.descriptor_mJ
eg = {k.strip(): float(v) for k, v in (s.rsplit("=", 1) for s in a.gate_mJ)}
rows, protocols = [], set()
for path in a.scores:
    d = json.load(open(path))
    protocols.add(d["protocol"])
    rows.append((d["gate"], ev.evaluate(d["scores"], d["revisit"], d["pred"], d["truth"], k=g["smooth_frames"],
                                        caught=g["revisits_caught"], tolerance=g["recall_tolerance"],
                                        gate_mJ_per_frame=eg.get(d["gate"]), descriptor_mJ_per_frame=ed)))
if len(protocols) > 1:
    raise SystemExit(f"the score files come from different protocols: {sorted(protocols)}")
rows.sort(key=lambda r: -r[1]["auroc"])
md = ev.table(rows)
os.makedirs(a.out, exist_ok=True)
open(f"{a.out}/gates_table.md", "w").write(f"Protocol: {protocols.pop()}. Descriptor energy per frame: "
                                           f"{ed if ed is not None else ev.NOT_MEASURED}.\n\n{md}\n")
json.dump(dict(rows), open(f"{a.out}/gates_table.json", "w"), indent=1)
print(md)
