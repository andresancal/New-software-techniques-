"""Do the draft's numbers reproduce? Two checks against draft_reference/results.json.

Quick check, no training (about 20 seconds). Runs the saved draft models gate_A.fbz and
gate_B.fbz and the SAD baseline on the GardensPoint images, software backend:
  python check_reproduction.py --saved-models

Full check, retrains with the original script (about 10 minutes on a laptop CPU):
  python gate.py data/gardenspoint runs/gardens_repro
  python check_reproduction.py runs/gardens_repro/results.json

Prints the draft's table (folds A / B) next to the new values and counts the cells that
are the same at 2 decimals, which is the precision of the table in the draft.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="?", help="results.json written by gate.py")
ap.add_argument("--saved-models", action="store_true")
ap.add_argument("--gardens", help="GardensPoint folder, if not the one in config.yaml")
a = ap.parse_args()
ref = json.load(open(os.path.join(HERE, "draft_reference/results.json")))
ROWS = [("float", "Floating point"), ("keras_4bit", "Keras 4-bit"), ("akida", "Akida model"), ("sad", "SAD baseline")]
COLS = [("Recall@1 within 2", lambda r: r["recall1_tol2"]), ("AUROC single", lambda r: r["gate"]["auroc"]),
        ("AUROC 5-frame", lambda r: r["gate_smooth"]["auroc"]), ("false wakes at 90%", lambda r: r["gate_smooth"]["false_wake@90"])]

if a.saved_models:
    import akida
    import gatelib as gl, evalproto as ev, other_gates as og
    cfg = gl.load_config()
    if a.gardens:
        cfg["data"]["gardens"] = os.path.abspath(a.gardens)

    def as_draft(scores, pred, p):
        m = ev.evaluate(scores, p["revisit"], pred, p["truth"])
        return {"recall1_tol2": m["recall1_within_2"], "gate": {"auroc": m["auroc_single_frame"]},
                "gate_smooth": {"auroc": m["auroc"], "false_wake@90": m["false_wake_rate_at_90"]}}
    new = {}
    for fold in "AB":
        model = akida.Model(os.path.join(HERE, cfg["models"][f"gardens_{fold}"]))
        new[fold] = {}
        for q in ("day_right", "night_right"):
            p = gl.gardens_protocol(cfg, fold, q)
            pot = model.predict(gl.load_inputs(p["queries"], 96, 64)).reshape(len(p["queries"]), -1)
            new[fold][q] = {"akida": as_draft(pot.max(1), pot.argmax(1), p), "sad": as_draft(*og.Sad().fit(p["keyframes"]).score(p["queries"]), p)}
elif a.results:
    new = json.load(open(a.results))
else:
    ap.error("give a results.json or --saved-models")

bad = total = 0
worst = 0.0
for q in ("day_right", "night_right"):
    print(f"\n{q}   (draft A / B  ->  this run A / B)")
    for key, label in ROWS:
        if key not in new["A"][q]:
            continue
        cells = []
        for name, get in COLS:
            d = [get(ref[f][q][key]) for f in "AB"]
            n = [get(new[f][q][key]) for f in "AB"]
            same = all(f"{x:.2f}" == f"{y:.2f}" for x, y in zip(d, n))
            total += 1
            bad += not same
            worst = max(worst, max(abs(x - y) for x, y in zip(d, n)))
            cells.append(f"{name}: {d[0]:.2f}/{d[1]:.2f} -> {n[0]:.2f}/{n[1]:.2f} {'ok' if same else 'DIFFERENT'}")
        print(f"  {label:15s} " + " | ".join(cells))
print(f"\n{total - bad} of {total} table cells are the same at 2 decimals. Largest difference: {worst:.4f}")
print("REPRODUCED" if bad == 0 else "NOT REPRODUCED at 2 decimals (the README says what small differences mean)")
sys.exit(0 if bad == 0 else 1)
