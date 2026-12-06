"""Energy per detected event and the draft's utility criterion, from measured numbers only.

Usage:
  python energy_report.py --gate-run runs/v2/board_kitti_06 --salad runs/v2/salad_kitti_06 --out runs/v2/board_kitti_06

  --gate-run   output folder of hil_run.py on the board (results.json holds Eg and the wake counts)
  --salad      output folder of salad_measure.py on the GPU (salad_results.json holds Ed). Left out, or with no
               salad_results.json in it: the gate's side is reported and the descriptor's side says "not measured".
  --above-idle use the energy above idle on both sides: the gate above the board's floor power and
               the descriptor above the GPU's idle power. Default: total energy on both sides
               (the board's statistics include its floor power, about 0.9 W on BrainChip's reference board).

Reports w, Eg, Ed and whether Eg < (1 - w) * Ed, and
  energy per detected event = (Eg * frames + Ed * wakes) / events detected.
An event is a new-or-changed frame in the mapped framing and a revisit in the draft framing.
Wakes count every reason, relocalization included.
If either energy was not measured the report says so and gives no number.
The report also copies the gate's energy per frame with and without the idle floor (hil_run.py, energy_per_frame).
"""
import argparse, json, os
import evalproto as ev

ap = argparse.ArgumentParser()
ap.add_argument("--gate-run", required=True)
ap.add_argument("--salad", default=None)
ap.add_argument("--above-idle", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()

run = json.load(open(f"{a.gate_run}/results.json"))
sal_file = f"{a.salad}/salad_results.json" if a.salad else None
sal = json.load(open(sal_file)) if sal_file and os.path.exists(sal_file) else {}
if run["backend"] != "board":
    print(f"note: {a.gate_run} is a {run['backend']} run: the gate energy is not measured")
t = run["at_this_threshold"]
eg = run["energy_inputs"]["gate_above_floor_mJ_per_frame" if a.above_idle else "gate_mJ_per_frame"]
ed = sal.get("energy_above_idle_mJ_per_frame" if a.above_idle else "energy_mJ_per_frame")
eg = eg if isinstance(eg, (int, float)) else None
ed = ed if isinstance(ed, (int, float)) else None
frames, wakes = run["frames"], run["hook"]["calls"]
e = ev.energy_per_detected_revisit(eg, ed, frames, wakes, t["events_detected"])
rep = {"protocol": run["protocol"], "framing": run["framing"], "gate_backend": run["backend"],
       "descriptor": sal.get("descriptor", ev.NOT_MEASURED), "descriptor_device": sal.get("device", ev.NOT_MEASURED),
       "descriptor_input": sal.get("input", ev.NOT_MEASURED), "descriptor_results": sal_file if sal else ev.NOT_MEASURED,
       "gate_energy_per_frame": run.get("energy_per_frame", ev.NOT_MEASURED),
       "gate_idle_before_inference": run.get("idle_before_inference", ev.NOT_MEASURED),
       "energy_kind": "above idle (board floor and GPU idle subtracted)" if a.above_idle else "total while running",
       "frames": frames, "wakes": wakes, "wakes_by_reason": run["wakes"], "events": t["events"],
       "events_detected": t["events_detected"], "threshold": run["threshold"], "threshold_source": run["threshold_source"],
       "energy_mJ_per_detected_event": ev.NOT_MEASURED if e is None else e,
       "descriptor_on_every_frame_mJ_per_event": None if ed is None or not t["events"] else ed * frames / t["events"],
       "utility": ev.utility(eg, ed, wakes / frames)}
if e is None:
    rep["missing"] = [n for n, v in (("gate energy per frame (needs the board run)", eg),
                                     ("descriptor energy per frame (needs the GPU run)", ed)) if v is None]
json.dump(rep, open(f"{a.out}/energy_report.json", "w"), indent=1)
u = rep["utility"]
print(f"w  = {u['w']:.3f}  ({wakes} wakes on {frames} frames: {run['wakes']})")
print(f"Eg = {u['Eg_mJ']} mJ per frame (gate, {run['backend']} backend)")
print(f"Ed = {u['Ed_mJ']} mJ per frame (descriptor)   [{rep['energy_kind']}]")
print("gate energy per frame, with and without the idle floor:", rep["gate_energy_per_frame"])
print(f"criterion Eg < (1 - w) * Ed: {u['criterion_holds']}" + (f"  (bound {u['bound_mJ']:.3f} mJ)" if "bound_mJ" in u else "  (not measured)"))
print("energy per detected event (mJ):", rep["energy_mJ_per_detected_event"])
if "missing" in rep:
    print("missing:", "; ".join(rep["missing"]))
print("written:", f"{a.out}/energy_report.json")
