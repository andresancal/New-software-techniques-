"""Writes RESULTS_SUMMARY.md: one section per dataset, every number copied from a stored result file.

Usage: python make_summary.py        (run it again after the board runs: the board tables fill in)

Sources: the result tables of README.md (written from runs/v2 by the evaluation scripts), runs/v2/cold2/results.md,
runs/v3/stlucia_mv/results.md, runs/v3/scaling/timing.md, the software dry runs (config.yaml, board_runs) and, when
they exist, runs/v2/board_<name>/. A number that is in none of them is written "not measured". Nothing is estimated.
"""
import json, os
import gatelib as gl

cfg = gl.load_config()
NM = "not measured"
path = lambda p: os.path.join(gl.HERE, p)
lines = lambda p: open(path(p)).read().split("\n") if os.path.exists(path(p)) else []


def tables(src, prefix):
    """The markdown tables under the heading that starts with prefix: [(line before the table, table lines)]."""
    i = next((k for k, l in enumerate(src) if l.startswith(prefix)), None)
    if i is None:
        return []
    out, cap, k = [], "", i + 1
    while k < len(src) and not (src[k].startswith("#") and src[k].lstrip("#").startswith(" ") and len(src[k]) - len(src[k].lstrip("#")) <= len(prefix) - len(prefix.lstrip("#"))):
        if src[k].startswith("|"):
            j = k
            while j < len(src) and src[j].startswith("|"):
                j += 1
            out.append((cap, src[k:j]))
            k = j
            continue
        if src[k].strip():
            cap = src[k]
        k += 1
    return out


def marked(table):
    """The table with a first column that says where each row was measured."""
    out = ["| Measured on " + table[0], "|---" + table[1]]
    for row in table[2:]:
        where = "" if "frames:" in row else "software backend" if ("Akida" in row or "Pretrained" in row) else "CPU, not an Akida model"
        out.append(f"| {where} " + row)
    return out


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def num(v, fmt="{:.4g}"):
    return NM if v is None or isinstance(v, str) else str(v) if isinstance(v, bool) else fmt.format(v)


def board_tables(names):
    """Software dry run of each board gate (measured), and the board run (measured only if runs/v2/board_<name> exists)."""
    runs = cfg["board_runs"]
    dry = {n: json.load(open(path(runs[n]["dry_run"] + "/results.json"))) if os.path.exists(path(runs[n]["dry_run"] + "/results.json")) else {} for n in names}
    L = ["Software dry run of the gates that go on the board (`hil_run.py`, oracle threshold):", "",
         "| Measured on | Quantity | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|---|" + "---|" * len(names)]
    for label, f in (("Model", lambda r: f"`{r['model']}`" if r else NM),
                     ("Sequence, frames", lambda r: f"{r['protocol']}, {r['frames']}" if r else NM),
                     ("AUROC, new against known", lambda r: num(get(r, "metrics", "mapped_framing", "auroc"), "{:.2f}")),
                     ("Oracle threshold", lambda r: num(get(r, "threshold"), "{:.4f}")),
                     ("Wakes at that threshold", lambda r: num(get(r, "hook", "calls"), "{}")),
                     ("`predict()` per frame on the host CPU, median ms", lambda r: num(get(r, "latency_ms", "median"), "{:.2f}"))):
        L.append(f"| software backend | {label} | " + " | ".join(f(dry[n]) for n in names) + " |")
    brd, cmp_, en = {}, {}, {}
    for n in names:
        d = path(f"runs/v2/board_{n}")
        r = json.load(open(f"{d}/results.json")) if os.path.exists(f"{d}/results.json") else {}
        brd[n] = r if r.get("backend") == "board" else {}
        cmp_[n] = json.load(open(f"{d}/comparison.json")) if brd[n] and os.path.exists(f"{d}/comparison.json") else {}
        en[n] = json.load(open(f"{d}/energy_report.json")) if brd[n] and os.path.exists(f"{d}/energy_report.json") else {}
    L += ["", "On the AKD1000 (`run_board_all.sh`, results in `runs/v2/board_<name>/`):", "",
          "| Measured on | Quantity | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|---|" + "---|" * len(names)]
    E = lambda n, *k: get(brd[n], "energy_per_frame", *k)
    for label, f in (
            ("Device version", lambda n: get(brd[n], "device_version") or NM),
            ("`predict()` per frame seen from the host, median ms", lambda n: num(get(brd[n], "latency_ms", "median"), "{:.2f}")),
            ("Frames per second of the chip for a batch (`model.statistics`)", lambda n: num(get(brd[n], "board", "fps"), "{:.1f}")),
            ("Idle floor before inference, mW", lambda n: num(E(n, "floor_mW"), "{:.1f}")),
            ("Energy per frame with the floor, mJ (board statistics)", lambda n: num(E(n, "from_board_statistics", "with_floor_mJ_per_frame"))),
            ("Energy per frame without the floor, mJ (board statistics)", lambda n: num(E(n, "from_board_statistics", "without_floor_mJ_per_frame"))),
            ("Energy per frame at the replay rate with the floor, mJ", lambda n: num(E(n, "at_the_replay_rate", "with_floor_mJ_per_frame"))),
            ("Energy per frame at the replay rate without the floor, mJ", lambda n: num(E(n, "at_the_replay_rate", "without_floor_mJ_per_frame"))),
            ("Board against software: correlation of the raw scores", lambda n: num(get(cmp_[n], "score_correlation"), "{:.6f}")),
            ("Board against software: largest absolute score difference", lambda n: num(get(cmp_[n], "score_max_abs_difference"))),
            ("Board against software: frames with another wake decision", lambda n: num(get(cmp_[n], "frames_with_another_wake_decision"), "{}")),
            ("Descriptor (SALAD on a GPU), mJ per frame", lambda n: num(get(en[n], "utility", "Ed_mJ"))),
            ("Energy per detected event, mJ", lambda n: num(get(en[n], "energy_mJ_per_detected_event"))),
            ("Utility criterion Eg < (1 - w) Ed holds", lambda n: num(get(en[n], "utility", "criterion_holds")))):
        where = "GPU" if label.startswith("Descriptor") else "board and GPU" if label.startswith(("Energy per detected", "Utility")) else "board"
        L.append(f"| {where} | {label} | " + " | ".join(f(n) for n in names) + " |")
    return L


def stlucia_mv_comparisons():
    """Per traverse and split, the Akida gate against SAD and HOG: counted by mean AUROC and by the interval criterion."""
    if not os.path.exists(path("runs/v3/stlucia_mv/results.json")):
        return []
    res = json.load(open(path("runs/v3/stlucia_mv/results.json")))["results"]
    mean = lambda runs: sum(m["auroc"] for m in runs) / len(runs)
    env = lambda runs: (min(m["interval95"][0] for m in runs), max(m["interval95"][1] for m in runs))
    hhmm = lambda t: t[-4:-2] + ":" + t[-2:]
    n = higher = 0
    above, below, lower = [], [], []
    for split in res:
        for t in cfg["stlucia_mv"]["traverses"]:
            for b, name in (("sad", "SAD"), ("hog", "HOG")):
                a_, b_ = res[split]["akida"][t], res[split][b][t]
                (al, ah), (bl, bh) = env(a_), env(b_)
                where = f"{hhmm(t)} against {name}, split {split}"
                n += 1
                higher += mean(a_) > mean(b_)
                lower += [where] if mean(a_) < mean(b_) else []
                above += [where] if al > bh else []
                below += [where] if ah < bl else []
    return ["", f"Per traverse, Akida gate against SAD and HOG with the same training views: {n} comparisons (4 traverses, 2 splits, 2 baselines).",
            f"By mean AUROC the Akida gate is higher in {higher} and lower in {len(lower)} ({'; '.join(lower) or 'none'}).",
            "Criterion for \"above\": the 95% block-bootstrap interval of the Akida gate (envelope over its seeds) lies entirely above the",
            f"baseline's interval. By that criterion it is above in {len(above)} ({'; '.join(above) or 'none'}), below in {len(below)}"
            f"{' (' + '; '.join(below) + ')' if below else ''}, and in the other {n - len(above) - len(below)} the intervals overlap."]


README = lines("README.md")
L = ["# Results summary", "",
     "Written by `python make_summary.py` from the stored result files. Nothing here is estimated.", "",
     "- **software backend**: an Akida model run on the Akida software backend on a CPU. Not the chip.",
     "- **CPU, not an Akida model**: SAD, HOG, the VPRTempo-style network and SALAD, computed with NumPy or PyTorch on a CPU.",
     "- **board**: measured on the AKD1000. No board run has been made yet, so every board row says \"not measured\".",
     "- **GPU**: the heavy descriptor (SALAD) on a GPU. Not run yet either.",
     "- **not measured**: there is no number. The command that would produce it is in `BOARD_CHECKLIST.md`.", "",
     "Cells of the AUROC tables: AUROC of new against known on the 5-frame mean, mean over seeds (min-max) [95% block-bootstrap",
     "interval], then the false-wake rate at 90% of the new frames detected with the oracle threshold. Mapped framing: the gate",
     "fires on a low score. Details of each experiment: `README.md`."]

# ---------- GardensPoint ----------
L += ["", "## GardensPoint Walking", "", "Keyframes `day_left`, 100 per fold. Cells: fold A / fold B."]
for cap, t in tables(README, "### GardensPoint Walking, mapped framing"):
    L += ["", "Query " + cap, ""] + marked(t)
L += [""] + board_tables(["gardens_A", "gardens_B"])

# ---------- St Lucia ----------
L += ["", "## St Lucia", "", "One view per keyframe: keyframes from the 08:45 traverse, queries the later traverses of the same day."]
for cap, t in tables(README, "### St Lucia, mapped framing"):
    L += ["", cap, ""] + marked(t)
mv = lines("runs/v3/stlucia_mv/results.md")
if mv:
    L += ["", "Several views per keyframe: all four traverses in training, parts of each held out (`stlucia_mv_eval.py`)."]
    for split in cfg["stlucia_mv"]["splits"]:
        tt = tables(mv, f"## Split {split}")
        head = next(l for l in mv if l.startswith(f"## Split {split}"))[3:]
        if tt:
            L += ["", head + ". Columns: the query traverse.", ""] + marked(tt[0][1])
        if len(tt) > 1:
            L += ["", "Recall@1 within 2 keyframes on the known frames:", ""] + marked(tt[1][1])
    L += stlucia_mv_comparisons()
else:
    L += ["", f"Several views per keyframe: {NM} (run `bash run_stlucia_mv.sh`)."]
L += ["", "Board gate of St Lucia: several views per keyframe, split A, seed 0, query traverse 08:45 (7 pieces of the drive).", ""] + board_tables(["stlucia_mv_A"])

# ---------- COLD ----------
L += ["", "## COLD-Freiburg", "", "First protocol: training light cloudy and night, held-out light sunny (four runs). Stairs area and toilet not in the map."]
t1 = tables(README, "### COLD, mapped framing")
if t1:
    L += [""] + marked(t1[0][1])
c2 = lines("runs/v2/cold2/results.md")
L += ["", "Second protocol: every light in training, held-out runs cloudy3, night3, sunny4, two splits of the rooms, extended path."]
for split in cfg["cold2"]["splits"]:
    tt = tables(c2, f"## Split {split}")
    head = next((l for l in c2 if l.startswith(f"## Split {split}")), f"## Split {split}")[3:]
    for k, title in ((0, "held-out runs of the standard path"), (1, "extended path"), (2, "Recall@1 within 2 keyframes on the known frames"),
                     (3, "setting all_notmap, rule with no threshold: detected / false wakes")):
        if len(tt) > k:
            L += ["", f"{head}; {title}:", ""] + marked(tt[k][1])
L += [""] + board_tables(["cold2_A", "cold2_B"])

# ---------- KITTI ----------
L += ["", "## KITTI odometry", "", "Keyframes from the first half of each drive, query the second half. No new work since the stored results."]
for cap, t in tables(README, "### KITTI, mapped framing")[:3]:
    L += ["", cap, ""] + marked(t)
L += ["", "| Measured on | Quantity | KITTI 00, 05, 06 |", "|---|---|---|", f"| board | Any quantity (hardware-in-the-loop dry runs were made on the software backend only) | {NM} |"]

# ---------- scaling ----------
sc = lines("runs/v3/scaling/timing.md")
L += ["", "## Time per frame against the number of stored keyframes (not a dataset)", ""]
if sc:
    i = next(k for k, l in enumerate(sc) if l.startswith("|"))
    L += [l for l in sc[:i] if l.strip()] + [""]
    t = [l for l in sc[i:] if l.startswith("|")]
    L += ["| Measured on " + t[0], "|---" + t[1]] + ["| CPU (SAD, HOG); software backend (Akida gate) " + r for r in t[2:]]
    L += ["", "| Measured on | Quantity | Any number of keyframes |", "|---|---|---|", f"| board | Time per frame of the gate on the chip | {NM} |"]
else:
    L += [f"{NM} (run `python scaling_timing.py`)."]
open(path("RESULTS_SUMMARY.md"), "w").write("\n".join(L) + "\n")
print(f"written: RESULTS_SUMMARY.md ({len(L)} lines)")
