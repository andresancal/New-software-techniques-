# Handoff

For whoever continues this work on another computer. Everything needed is in
this folder or is downloaded by a command given here. All commands run from
the folder that holds this file.

## 1. What the project is

A small spiking network on the BrainChip Akida AKD1000 looks at every camera
frame of a robot and scores how much the view looks like a stored keyframe.
A low score (new place, or a known place that changed) wakes the heavy place
descriptor (SALAD on a GPU); otherwise the descriptor stays off.
The question is whether this gate saves energy without missing new places.
Details, protocol and every table: `README.md`.

## 2. What is done, and where the results are

Everything so far ran on the Akida **software backend** on a CPU. Nothing has
run on a board or on a GPU.

| Done | Where |
|---|---|
| Gates trained and evaluated on GardensPoint, St Lucia (one view and several views per keyframe), COLD (two protocols) and KITTI, against SAD, HOG and other gates | Tables and what they say: `README.md`, "Current numbers". One table per dataset, each number marked software backend or board: `RESULTS_SUMMARY.md`. Files: `runs/v2/`, `runs/v3/` |
| The first round (draft framing) and its verification | `runs/v1/`, `runs/verify/`, `VERIFICATION.md`, `draft_reference/` |
| Time per frame against the number of keyframes (CPU) | `runs/v3/scaling/` |
| The five gates that go on the board map on the AKD1000 device model (4 of 78 neural processors each) and their software dry runs give the stored scores | `runs/v2/dry_gardens_{A,B}/`, `runs/v3/dry_cold2_{A,B}/`, `runs/v3/dry_stlucia_mv_A/`, `runs/v3/software_check.json` |
| Board pipeline in one command, written and exercised with a **simulated** device only | `run_board_all.sh`, `board_runs.py`, `hil_run.py`, `compare_board.py`, `energy_report.py`, `BOARD_CHECKLIST.md` |
| GPU script for the heavy descriptor, run on a CPU with small subsets only | `salad_measure.py` |

## 3. What is left

Order of work on the new computer:

1. Environment: section 4.
2. Data: section 5.
3. Confirm the setup on the software backend: section 7. Do not touch the
   board before this says `SETUP CONFIRMED`.
4. The board runs, the GPU run and the summary, below.

**a. Board runs** (AKD1000 connected, its driver installed). Details and what
to check when a step fails: `BOARD_CHECKLIST.md`.

```bash
bash run_board_all.sh
```

It runs `check_board.py`, then the five board runs (GardensPoint folds A and
B, COLD second protocol splits A and B, St Lucia several views split A), then
`energy_report.py`. Each run
writes to `runs/v2/board_<name>/`. With no device it stops with a message and
exit code 1; nothing falls back to the software backend.

**b. SALAD on a GPU** (a machine with an NVIDIA GPU and CUDA; this folder and
the data of section 5 on it):

```bash
git clone https://github.com/serizba/salad ../salad
python3 -m venv .venv-gpu
.venv-gpu/bin/pip install -r requirements-gpu.txt
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset gardens --fold A --query day_right    --out runs/v2/salad_gardens_A
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset gardens --fold B --query day_right    --out runs/v2/salad_gardens_B
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset cold2   --fold A --query seq1_cloudy3 --out runs/v2/salad_cold2_A
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset cold2   --fold B --query seq1_cloudy3 --out runs/v2/salad_cold2_B
.venv-gpu/bin/python salad_measure.py --salad-repo ../salad --dataset stlucia_mv --fold A --query 100909_0845 --out runs/v2/salad_stlucia_mv_A
```

Then, on the machine that has the board results (copy `runs/v2/salad_*`
there), the energy per detected event and the utility criterion:

```bash
for N in gardens_A gardens_B cold2_A cold2_B stlucia_mv_A; do
  python energy_report.py --gate-run runs/v2/board_$N --salad runs/v2/salad_$N --out runs/v2/board_$N
done
```

**c. The summary**, after a and b:

```bash
python make_summary.py        # rewrites RESULTS_SUMMARY.md; the rows that say "not measured" fill in
```

It reads `runs/v2/board_<name>/results.json`, `comparison.json` and
`energy_report.json`. Rows stay "not measured" for whatever was not run.

## 4. Environment

Python **3.11.18**, Linux x86_64, CPU only (4 cores were used). Any Python
3.11.x should do; Akida 2.19.3 has no wheels for newer Python versions.

```bash
bash setup_env.sh             # .venv from requirements.lock.txt, then selftest.py: 1 to 2 minutes here (1.2 GB of packages downloaded), 3.4 GB on disk
source .venv/bin/activate
```

Expected last lines: `all checks passed` and `Environment ready`.

- `requirements.lock.txt`: every package with its exact version (128 lines,
  `pip freeze` of the environment that made the results). Tested: a fresh
  virtual environment from this file runs `selftest.py` to `all checks passed`.
- `requirements.txt`: only the top-level pins (akida 2.19.3, cnn2snn 2.19.3,
  quantizeml 1.2.5, akida-models 1.14.2, tensorflow 2.19.1, tf-keras 2.19.0,
  numpy 2.1.3, ...). For a platform where the lock file does not install,
  for example an ARM host of the board: `bash setup_env.sh requirements.txt`.
  Not tested on ARM.
- `requirements-gpu.txt`: for `salad_measure.py` on the GPU machine only.
- If `python3.11` has another name: `PYTHON=/path/to/python3.11 bash setup_env.sh`.

## 5. Data

No dataset file is in git (`data/` is ignored). Sources and licenses:
`README.md`, step 2.

```bash
bash get_data.sh              # all three; or: bash get_data.sh gardens | cold | stlucia
python check_data.py          # last line: DATA OK
```

| Dataset | Command alone | Read from the network | Kept on disk | Time here |
|---|---|---|---|---|
| GardensPoint Walking | `bash get_data.sh gardens` | 31 MB | 32 MB | 3 s |
| COLD, 15 runs | `bash get_data.sh cold` | about 4.5 GB, as streams (about 300 MB per run, nothing but the reduced camera images is stored) | 434 MB | 21 minutes |
| St Lucia, 4 traverses of 10 September 2009 | `bash get_data.sh stlucia` | about 640 MB (the videos are deleted after the frames are cut) | 221 MB | 52 s |

Expected layout:

```
data/gardenspoint/day_left/Image000.jpg ... Image199.jpg      also day_right/, night_right/: 200 images each
data/cold/<run>/frames.csv                                    file,t,x,y,a  (image, time, pose)
data/cold/<run>/places.lst
data/cold/<run>/frames/<time>.jpg
     <run>: seq1_cloudy1 seq1_cloudy2 seq1_cloudy3 seq1_night1 seq1_night2 seq1_night3 seq1_sunny1 seq1_sunny2
            seq1_sunny3 seq1_sunny4 seq2_cloudy1 seq2_sunny1 seq3_cloudy1 seq3_sunny1 saarbruecken_seq1_night1
data/stlucia/<traverse>/frames.csv                            file,video_frame,lat,lon,dist_m,heading_deg
data/stlucia/<traverse>/fGPS.txt
data/stlucia/<traverse>/frames/000000.jpg ...
     <traverse>: 100909_0845 100909_1000 100909_1210 100909_1410
```

`check_data.py` prints one line per folder with its number of frames and the
number it must have (for example `data/cold/seq1_cloudy3: 1672 frames`), and
exits with code 1 if a folder is missing or has another count. The download
scripts skip what is already there, so after a broken download run the same
command again. For COLD, `curl: (23)` messages are expected: the reader stops
each stream after the camera images. A COLD stream that breaks earlier
(`curl: (56) ... Connection reset by peer`, then a Python traceback) is
started again by the script, up to 3 times; this happened once in the test of
this file.

The board runs need all three: GardensPoint, COLD and St Lucia. KITTI is not needed for anything that is left; its tables are kept as
they are (`python prep_kitti.py --seq 00 05 06`, 2.1 GB, if wanted).

## 6. Models

In git, nothing to regenerate:

| Needed for | Files |
|---|---|
| Board runs, GardensPoint | `draft_reference/gate_A.fbz`, `gate_B.fbz`; thresholds from `runs/v2/dry_gardens_{A,B}/results.json` |
| Board runs, COLD | `runs/v2/cold2_{A,B}_all/seed0/gate.fbz`; thresholds from `runs/v3/dry_cold2_{A,B}/results.json` |
| Board run, St Lucia | `runs/v3/stlucia_mv_A/seed0/gate.fbz`; threshold from `runs/v3/dry_stlucia_mv_A/results.json` |
| GardensPoint table | `runs/v2/gardens_{A,B}/seed{0,1,2}/gate.fbz`, `draft_reference/gate_{A,B}.fbz` |
| COLD tables | `runs/v2/cold2_{A,B}_{1,all,all_notmap}/seed{0,1,2}/gate.fbz` (second protocol), `runs/v2/cold_{v1,v2,vall}/seed{0,1,2}/gate.fbz` (first) |
| St Lucia tables | `runs/v3/stlucia_mv_{A,B}/seed{0,1,2}/gate.fbz` (several views), `runs/v2/stlucia_{A,B}/seed{0,1,2}/gate.fbz` (one view) |
| KITTI tables | `runs/v2/kitti_{00,05,06}/seed{0,1,2}/gate.fbz`, `runs/v1/kitti_*/gate.fbz` |

`python board_runs.py check` confirms the five board gates exist, load and map.

Not in git:

- **The pretrained gate** (`gate_edge.fbz`, the rows "pretrained backbone +
  on-chip learning" of the GardensPoint, one-view St Lucia and KITTI tables).
  Its scores are in git (`runs/v2/*/pretrained_224_r*/scores_akida_pretrained.json`),
  its models are not. To make them again, for example on GardensPoint:
  `python gate_pretrained.py --dataset gardens --fold A --out runs/v2/gardens_A/pretrained_224_r1`
  (28 s in the test of this file; the first run downloads the 16 MB backbone
  from `data.brainchip.com`). The learning step has no seed in akida 2.19.3,
  so a new model gives slightly different numbers than the stored ones: the
  test gave an AUROC of 0.92 where the stored repeat has 0.91. The command
  overwrites the two stored JSON files of that repeat;
  `git checkout -- runs/v2/gardens_A` puts them back. It is not needed for
  the board runs.
- **The SALAD descriptors at 126x126** (`descriptors.npz`, the SALAD rows of
  the one-view St Lucia and KITTI tables). Made by `salad_measure.py --size
  126 --device cpu` (`README.md`, step 13); needs PyTorch and the SALAD
  repository. Not needed for anything that is left.
- **Training again** is not needed. If wanted: `run_gardens.sh` (about 45
  minutes), `run_cold2.sh` (about 3 hours on 4 cores), `run_stlucia_mv.sh`
  (about 1 hour), `run_stlucia.sh`, `run_cold.sh` (about 50 minutes). A gate
  trained again with the same seed was not checked to be bit-identical on
  another machine.
- **Images with dataset frames** (contact sheets of `runs/label_check/`,
  example sheets): written again by `python cold2_check.py`,
  `python prep_cold.py --check`, `python prep_stlucia.py --check`,
  `python stlucia_mv_check.py` (2 to 15 s each; all four ran in the test of
  this file, and the leakage tests of the three that have one passed) and `python check_labels.py`
  (KITTI, needs the KITTI data, not run in the test). The label counts they
  write come out identical to the stored ones. The two map plots
  `runs/label_check/cold2_map_{A,B}.png` are drawn again and differ in their
  bytes, so `git status` shows them as modified.

## 7. Confirm the setup on the software backend

```bash
bash confirm_setup.sh             # data, self-test, the draft's table, the five board gates: 45 s
bash confirm_setup.sh tables      # the same, then the three tables below made again and compared: 20 minutes more
```

Expected last line: `SETUP CONFIRMED`. The script makes each table again with
its evaluation script, compares it line by line with the stored one, prints
`SAME` or `DIFFERENT`, and puts the stored files back. Lines of the pretrained
gate and of SALAD are left out of the comparison (section 6). In the test of
this file, in a clean clone with freshly downloaded data, every table came
out `SAME`.

What it runs, and the numbers to expect:

| Dataset | Command | Time here | Expected |
|---|---|---|---|
| GardensPoint, the draft's table | `python check_reproduction.py --saved-models` | 10 s | `16 of 16 table cells are the same at 2 decimals`, `REPRODUCED`. Akida model, `day_right`, AUROC on the 5-frame mean: 0.93 (fold A), 0.88 (fold B) |
| GardensPoint, COLD and St Lucia, the five board gates | `python board_runs.py software` | 28 s | Five lines `MATCH`, largest score difference 0.0. AUROC: `gardens_A` 0.9326, `gardens_B` 0.8805, `cold2_A` 0.9944, `cold2_B` 0.8984, `stlucia_mv_A` 0.8033. Oracle thresholds 4.3450, 5.1086, 2.5485, 5.9963, 5.1862. Wakes 115, 112, 165, 410, 740 |
| GardensPoint table (`README.md`, "GardensPoint Walking, mapped framing") | `python gardens_eval.py` | 2 minutes | `runs/v2/gardens/day_right_mapped.md`: Akida gate trained from scratch 0.93 (0.91-0.95) fold A, 0.85 (0.81-0.89) fold B; SAD 0.78, 0.89; HOG 0.80, 0.82 |
| COLD table (`README.md`, "COLD, second protocol") | `python cold2_eval.py` | 15 minutes | `runs/v2/cold2/results.md`, split A, held-out runs pooled, setting `all`: Akida gate 0.97 (0.96-0.98) [0.94-0.99], SAD 0.86 [0.82-0.91], HOG 0.96 [0.93-0.98] |
| St Lucia table (`README.md`, "St Lucia, several views per keyframe") | `python stlucia_mv_eval.py` | 3 minutes | `runs/v3/stlucia_mv/results.md`, all traverses pooled: Akida gate 0.92 on both splits, SAD 0.84 and 0.84, HOG 0.85 and 0.89. The file comes out byte-identical |

Run by hand, the three evaluation scripts overwrite the stored result files.
Without the pretrained models, `gardens_eval.py` then drops the pretrained row
and adds `Not run (files missing): akida_pretrained_224`; every other line is
the same. `git checkout -- runs/` puts the stored files back.
`confirm_setup.sh` does this by itself.

`board_runs.py software` rewrites `runs/v3/dry_cold2_*`,
`runs/v3/dry_stlucia_mv_A`, `runs/v3/swcheck_*` and
`runs/v3/software_check.json`. Their scores and thresholds come out the
same; the timing columns differ from run to run, so `git status` shows the
`frames.csv` and `results.json` of these five folders as modified. That is
expected. For the same reason `python make_summary.py` then changes one row of
`RESULTS_SUMMARY.md` (`predict()` per frame on the host CPU).

Other tables, same pattern: `bash confirm_setup.sh stlucia` (one view per
keyframe, `stlucia_eval.py`, 8 minutes) and `bash confirm_setup.sh cold`
(first COLD protocol, `cold_eval.py`, 3 minutes).

What the test of this file covered: a clone of the repository in an empty
folder, an empty package cache, sections 4, 5 and 7 from the top, then
`python board_runs.py check`, `bash run_board_all.sh` without a board (it
stops at step 1 with `No Akida device found`, exit code 1),
`python make_summary.py`, the four label-check scripts and the
`gate_pretrained.py` command of section 6. Not covered: the board, the GPU
commands of section 3b, `energy_report.py`, anything with KITTI.

## 8. Board

`BOARD_CHECKLIST.md` has every step with its command, runtime, expected files
and what to check when it fails.

**The board path has only run against a simulated device.** A stand-in object
with the same interface was used to check that the code runs to the end, that
the files are written and that the energy arithmetic matches a hand
calculation. No number from that is a measurement, and nothing proves the
code works with the real driver. Expect to fix things on the first real run:
the power meter interface, the mapping mode (`board: map_mode` in
`config.yaml` is `AllNps`; the fit was checked with `Minimal`), and the time
of the board-against-software pass are the likely places.

## 9. Known issues, and what depends on the machine

- **Nothing measured on hardware.** Every board and GPU cell in
  `RESULTS_SUMMARY.md` says "not measured".
- **Thresholds are oracle thresholds** (set on the scored frames). The board
  runs are for energy, speed and agreement with the software backend, not for
  the false-wake rate.
- **Pretrained gate**: models not in git, not reproducible run to run
  (section 6).
- **Times depend on the machine**: the scaling table (`runs/v3/scaling/`), the
  `latency_ms` and `infer_ms` fields of the dry runs, every runtime in this
  file (4 cores of an Intel Xeon at 2.3 GHz).
- **Lock file**: Linux x86_64 and Python 3.11 only. Elsewhere use
  `requirements.txt`; the results were not checked there.
- **Network**: the downloads need `www.tu-chemnitz.de` (GardensPoint),
  `www.cas.kth.se` (COLD), `huggingface.co` (St Lucia), `pypi.org`; the
  pretrained gate needs `data.brainchip.com`; the GPU run needs
  `github.com` and `dl.fbaipublicfiles.com`. Behind a proxy or an allowlist,
  these hosts must be open.
- **Absolute paths**: none in the code or in the result files. Scripts find
  their folder from their own location. Seven old log files carried the path
  of the virtual environment of the first machine in one warning line; it was
  shortened to `.venv/...`.
- **Environment variables**: none is required. Optional: `PYTHON` (interpreter
  for `setup_env.sh`), `GATE_CONFIG` (another `config.yaml`), `S1` and `S2`
  (training steps of the original `gate.py`).
- **Cached files outside this folder**: none is needed. Created on first use:
  the backbone of the pretrained gate (Keras cache, `~/.keras/`), and on the
  GPU machine the DINOv2 code and the SALAD checkpoint, 352 MB (torch hub
  cache, `~/.cache/torch/hub/`).
- **Ignored by git, so absent after a clone**: `.venv/`, `data/`,
  `runs/v2/logs/`, `runs/v3/logs/`, the images with dataset frames,
  `descriptors.npz` of the GPU run.
- **`gate.py`, `on_chip.py`, `fit_check.py` and `draft_reference/`** are the
  original draft and are kept unchanged on purpose.
- **St Lucia 15:45** was not run: that time of day exists only on other days
  than the four traverses used.

## 10. Rules kept so far

- A number is written only if it was run. Anything else is "not run" or "not
  measured". Nothing is estimated.
- Software backend and board are never mixed: every number says which one.
- `runs/v1/`, the stored results of `runs/v2/`, `draft_reference/` and the
  three original scripts are not modified. New software results go to
  `runs/v3/`; board runs go to `runs/v2/board_<name>/`.
- No tuning rounds on held-out data: a new experiment is run once and
  reported as it comes out. Existing models are not trained again.
- Labels are looked at (contact sheets, counts, leakage test) before any
  metric is reported.
- No dataset files and no large binaries in git.
- Words: keyframes, gate, wake, known, new.
