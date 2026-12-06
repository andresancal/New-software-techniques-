"""The five gates that go on the board (config.yaml, board_runs): check them, run them in software, run them on the board.

  python board_runs.py check      each .fbz exists, loads and maps on the AKD1000 device model with MapMode.Minimal;
                                  prints the number of neural processors. No board needed.
  python board_runs.py software   each gate through hil_run.py on the software backend, then compared with the stored
                                  results (GardensPoint: the dry run in runs/v2; COLD: the scores of cold2_eval.py;
                                  St Lucia several views: the scores of stlucia_mv_eval.py). COLD and St Lucia have
                                  no stored dry run in runs/v2, so this also writes it (runs/v3/dry_cold2_<split>,
                                  runs/v3/dry_stlucia_mv_<split>): the board run takes its threshold from there.
                                  Writes runs/v3/software_check.json.
  python board_runs.py board      each gate through hil_run.py --backend board with the threshold of its dry run,
                                  into runs/v2/board_<name>/, then compare_board.py against the dry run.
                                  Stops with a message if no device is found. Never uses the software backend.
  Add names to run only some: python board_runs.py board gardens_A cold2_A
"""
import json, os, subprocess, sys
import numpy as np
import gatelib as gl

cfg = gl.load_config()
RUNS = cfg["board_runs"]
if len(sys.argv) < 2 or sys.argv[1] not in ("check", "software", "board"):
    raise SystemExit(__doc__)
what, names = sys.argv[1], sys.argv[2:] or list(RUNS)
for n in names:
    if n not in RUNS:
        raise SystemExit(f"error: {n} is not in board_runs of config.yaml ({', '.join(RUNS)})")
path = lambda p: os.path.join(gl.HERE, p)


def hil(name, extra, out):
    r = RUNS[name]
    cmd = [sys.executable, path("hil_run.py"), *r["args"].split(), "--model", path(r["model"]), "--out", path(out), *extra]
    print("\n$ python hil_run.py", r["args"], "--model", r["model"], "--out", out, *extra, flush=True)
    return subprocess.run(cmd, cwd=gl.HERE).returncode


if what == "check":
    import akida
    bad = 0
    print(f"akida {akida.__version__}, device model AKD1000 ({len(akida.AKD1000().mesh.nps)} neural processors), MapMode.Minimal")
    for n in names:
        f = path(RUNS[n]["model"])
        if not os.path.exists(f):
            print(f"{n}: MISSING {RUNS[n]['model']}")
            bad += 1
            continue
        try:
            m = akida.Model(f)
            fit = gl.processors(f, "Minimal")
            print(f"{n}: {RUNS[n]['model']}  loads, input {m.input_shape}, {m.output_shape[-1]} outputs, "
                  f"maps with {fit['processors']} neural processors of {fit['of']} in {fit['sequences']} pass")
        except Exception as e:
            print(f"{n}: FAILED {RUNS[n]['model']}: {e}")
            bad += 1
    sys.exit(1 if bad else 0)

if what == "software":
    import csv
    rep, bad = {}, 0
    for n in names:
        r = RUNS[n]
        stored_dry = os.path.exists(path(r["dry_run"] + "/results.json")) and r["dry_run"].startswith("runs/v2/")
        out = f"runs/v3/swcheck_{n}" if stored_dry else r["dry_run"]      # a stored dry run in runs/v2 is never written over
        if hil(n, ["--backend", "software", "--fps", "0", "--oracle-threshold"], out):
            raise SystemExit(f"error: the software run of {n} failed")
        new = json.load(open(path(out + "/results.json")))
        rows = list(csv.DictReader(open(path(out + "/frames.csv"))))
        score = np.array([float(x["score"]) for x in rows])
        c = {"run": out, "frames": len(rows), "auroc": new["metrics"]["mapped_framing"]["auroc"], "threshold": new["threshold"], "wakes": new["wakes"]}
        if stored_dry:                                   # GardensPoint: against the stored dry run
            old = json.load(open(path(r["dry_run"] + "/results.json")))
            old_score = np.array([float(x["score"]) for x in csv.DictReader(open(path(r["dry_run"] + "/frames.csv")))])
            c.update({"stored": r["dry_run"], "stored_auroc": old["metrics"]["mapped_framing"]["auroc"], "stored_threshold": old["threshold"],
                      "stored_wakes": old["wakes"], "same_model_file": old["model_sha256"] == new["model_sha256"]})
            c["match"] = bool(c["same_model_file"] and c["wakes"] == c["stored_wakes"] and abs(c["threshold"] - c["stored_threshold"]) < 1e-9)
        else:                                            # against the per-frame scores saved by the evaluation script
            a = dict(zip(r["args"].split()[::2], r["args"].split()[1::2]))
            split, q = a["--fold"], a["--query"]
            seed = int(r["model"].split("/seed")[1].split("/")[0])
            if a["--dataset"] == "cold2":                # cold2_eval.py
                setting = a["--views"]
                old_score = np.load(path(f"runs/v2/cold2/scores_{split}.npz"))[f"{setting}/akida/{seed}/{q}"]
                c.update({"stored": f"runs/v2/cold2/scores_{split}.npz, {setting}/akida/{seed}/{q}",
                          "stored_auroc": json.load(open(path("runs/v2/cold2/results.json")))["results"][split][setting]["akida"][q][seed]["auroc"]})
            elif a["--dataset"] == "stlucia_mv":         # stlucia_mv_eval.py; its seeds are stored in the order 0, 1, 2
                old_score = np.load(path(f"runs/v3/stlucia_mv/scores_{split}.npz"))[f"akida/{seed}/{q}"]
                c.update({"stored": f"runs/v3/stlucia_mv/scores_{split}.npz, akida/{seed}/{q}",
                          "stored_auroc": json.load(open(path("runs/v3/stlucia_mv/results.json")))["results"][split]["akida"][q][seed]["auroc"]})
            else:
                raise SystemExit(f"error: {n}: no stored scores are known for --dataset {a['--dataset']}")
            c["match"] = True
        c["score_max_abs_difference"] = float(np.abs(score - old_score).max()) if len(score) == len(old_score) else None
        c["match"] = bool(c["match"] and c["score_max_abs_difference"] is not None and c["score_max_abs_difference"] < 1e-4
                          and abs(c["auroc"] - c["stored_auroc"]) < 1e-6)
        rep[n] = c
        bad += not c["match"]
    os.makedirs(path("runs/v3"), exist_ok=True)
    json.dump(rep, open(path("runs/v3/software_check.json"), "w"), indent=1)
    print("\nSoftware backend through hil_run.py against the stored results:")
    for n, c in rep.items():
        print(f"  {n}: {'MATCH' if c['match'] else 'MISMATCH'}  frames {c['frames']}, largest score difference {c['score_max_abs_difference']}, "
              f"AUROC {c['auroc']:.4f} (stored {c['stored_auroc']:.4f}), threshold {c['threshold']:.4f}"
              + (f" (stored {c['stored_threshold']:.4f}), wakes {c['wakes']} (stored {c['stored_wakes']})" if "stored_wakes" in c else ""))
    print("written: runs/v3/software_check.json")
    sys.exit(1 if bad else 0)

# ---------- board ----------
import akida
try:
    devices = akida.devices()
except Exception as e:
    raise SystemExit(f"error: akida.devices() failed ({e}). Run: python check_board.py")
if not devices:
    raise SystemExit("error: NO AKIDA DEVICE FOUND. Nothing was run. This command never uses the software backend.\n"
                     "Check with: python check_board.py   (board plugged in? driver loaded: lsmod | grep akida? /dev/akida* readable?)")
for n in names:
    dry = RUNS[n]["dry_run"] + "/results.json"
    if not os.path.exists(path(dry)):
        raise SystemExit(f"error: {dry} not found. Make the software dry runs first: python board_runs.py software")
for n in names:
    out = f"runs/v2/board_{n}"
    if hil(n, ["--backend", "board", "--threshold-from", path(RUNS[n]["dry_run"] + "/results.json")], out):
        raise SystemExit(f"error: the board run of {n} failed. See the message above and BOARD_CHECKLIST.md.")
    subprocess.run([sys.executable, path("compare_board.py"), path(out), path(RUNS[n]["dry_run"])], cwd=gl.HERE)
print("\nboard runs written:", ", ".join(f"runs/v2/board_{n}" for n in names))
